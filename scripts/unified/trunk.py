"""State encoder and view-specific input adapters. Matrix order is [inputs, outputs]."""
import hashlib
import math
import torch
from torch import nn

CORE = ("node_projection.0", "node_projection.1", "message_projection.0",
        "message_projection.1", "global_projection.0", "global_projection.1",
        "relation_embedding.0")
ADAPTERS = {
    "reader.player": (27, 64), "reader.object": (78, 32),
    "value.player": (72, 32), "value.object": (40, 32),
    "value.scorer": (160, 32), "value.final": (32, 1),
}


def init_dense(p, k, d, h, device, seed):
    # The generator for one tensor must not depend on how many layers come before it.
    g = torch.Generator().manual_seed(int.from_bytes(
        hashlib.sha256(f'{seed}:{k}'.encode()).digest()[:8], 'little'))
    r = (6 / (d + h))**0.5
    p[k + '.0'] = nn.Parameter(torch.empty(d, h).uniform_(-r, r, generator=g).to(device))
    p[k + '.1'] = nn.Parameter(torch.zeros(h, device=device))


def init_graph(p, arm, device, seed=42):
    if arm == 'A':
        init_dense(p, 'value.scorer', 384, 32, device, seed)
        init_dense(p, 'value.final', 32, 1, device, seed)
        return
    if arm not in ('B','C'):
        raise ValueError(arm)
    for name, (d,h) in ADAPTERS.items():
        init_dense(p, 'views.'+name, d, h, device, seed)
    gen = torch.Generator().manual_seed(seed+37)
    p['views.zone'] = nn.Parameter(torch.empty(3,32).uniform_(-.1,.1,generator=gen).to(device))
    if arm == 'B':
        for task in ('reader','value'):
            for name in CORE:
                p[task + '.trunk.' + name] = nn.Parameter(p['actor.' + name].detach().clone())


def linear(p, name, x):
    return x @ p[name+'.0'] + p[name+'.1']


def core(p, arm, task, seats, objects, mask, side):
    # Both adapters use the same update as the one-pass policy graph.
    # Each object has an edge to the seat it belongs to. Relation 0 is ownership.
    prefix = 'actor.' if arm == 'C' else task+'.trunk.'
    def project(k,x):
        return linear(p, prefix+k+'_projection', x).relu()
    seat_nodes = project('node',seats)
    obj = project('node',objects)
    owner = torch.where(side.unsqueeze(-1).bool(),seat_nodes[:,1:2],seat_nodes[:,:1])
    rel = p[prefix+'relation_embedding.0'][0].expand_as(owner)
    obj = obj + project('message', torch.cat((obj, owner, rel), dim=-1))
    if mask is None:
        total = seat_nodes.sum(1) + obj.view(len(obj),2,3,32).sum(2).sum(1)
        mean = total / (2 + objects.size(1))
    else:
        obj = obj * mask.unsqueeze(-1)
        total = seat_nodes.sum(1) + obj.sum(1)
        mean = total / (2 + mask.sum(1, keepdim=True))
    g = project('global',torch.cat((seats.mean(1), mean, total*.125), dim=-1))
    return g, seat_nodes, obj, mean


def reader_board(p, arm, inputs, direct, mask, side):
    seats = linear(p, 'views.reader.player', direct).reshape(-1,2,32)
    objects = linear(p, 'views.reader.object', inputs)
    g, _, _, mean = core(p, arm, 'reader', seats, objects, mask, side)
    return torch.cat((g, mean), dim=-1)


def value_logit(p, arm, x):
    # x contains two rows in hero order, already scaled and clamped.
    if arm == 'A':
        features = torch.cat((x, x.flip(1)), dim=2)
        prefix = 'value.'
    else:
        prefix = 'views.value.'
        seats = linear(p, prefix+'player', torch.cat((x[:,:,:64],x[:,:,184:]), dim=2))
        objects = linear(p, prefix+'object', x[:,:,64:184].reshape(-1,2,3,40))
        objects = (objects + p['views.zone']).reshape(-1,6,32)
        owners = torch.arange(6,device=x.device).div(3,rounding_mode='floor').expand(len(x), -1)
        g, players, nodes, _ = core(p,arm,'value',seats,objects,None,owners)
        each = torch.cat((players, nodes.reshape(-1,2,3,32).mean(2)), dim=2)
        features = torch.cat((g.unsqueeze(1).expand(-1,2,-1),each,each.flip(1)), dim=2)
    logits = linear(p,prefix+'final',linear(p,prefix+'scorer',features).relu()).squeeze(-1)
    return (logits[:,0]-logits[:,1])*.5


def graph_file(p, arm):
    def data(name):
        return p[name].detach().cpu().tolist()
    def layer(name):
        return dict(kernel=data(name+'.0'),bias=data(name+'.1'))
    if arm == 'A':
        return None
    def separate(task):
        if arm != 'B':
            return None
        prefix = task+'.trunk.'
        return dict(node=layer(prefix+'node_projection'),message=layer(prefix+'message_projection'),
                    global_layer=layer(prefix+'global_projection'),relation=data(prefix+'relation_embedding.0')[0])
    return dict(version=1,arm=arm,reader_core=separate('reader'),value_core=separate('value'),
                zone=data('views.zone'),
                reader_players=[dict(kernel=[r[i:i+32] for r in data('views.reader.player.0')],
                                     bias=data('views.reader.player.1')[i:i+32]) for i in (0,32)],
                out=[x[0] for x in data('views.value.final.0')],
                **{k.replace('.','_'):layer('views.'+k) for k in ADAPTERS
                   if k not in ('reader.player','value.final')})
