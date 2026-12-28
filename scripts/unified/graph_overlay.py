"""Integrate the graph heads in a scratch copy of the pinned inference runtime."""
import shutil
import subprocess
from pathlib import Path
from value_overlay import replace


def apply(src):
    here = Path(__file__).parent
    shutil.copyfile(here/'graph.rs',src/'graph.rs')
    with (src/'lib.rs').open('a') as f:
        f.write('\nmod graph;\n')
    with (src/'actor.rs').open('a') as f:
        f.write("""
impl Actor {
    pub(crate) fn shared_core(&self) -> crate::graph::Core {
        crate::graph::Core {
            node: (&self.node_projection).into(),
            message: (&self.message).into(),
            global_layer: (&self.global).into(),
            relation: self.relation[0],
        }
    }
}
""")
    path=src/'assets.rs'
    s=path.read_text()
    i=s.index('        let belief = Belief::load(dir,')
    j=s.index('\n    }',i)
    s=s[:i]+"""        let mut belief = Belief::load(dir, &mut w)?;
        w.check_empty()?;
        let mut models=Models::load(models)?;
        crate::graph::attach(dir,&core.policy.actor,&mut belief.net,&mut models.sampled)?;
        Ok(Self {core, belief, models})"""+s[j:]
    path.write_text(s)
    path=src/'reader.rs'
    s=replace(path.read_text(),'pub struct Reader {','''pub struct Reader {
    pub(crate) graph: Option<crate::graph::BeliefView>,''')
    s=replace(s, '            cards,\n            table,','            graph: None,\n            cards,\n            table,')
    s=replace(s, '            let mut features = [0.; 14];','''            if self.graph.is_some() { continue; }
            let mut features = [0.; 14];''')
    s=replace(s,'        let pooled = self.board.apply(','''        if let Some(graph) = &self.graph {
            node = graph.encode(&self.cards, objects, &direct);
        }
        let pooled = self.board.apply(''')
    path.write_text(s)
    path=src/'value.rs'
    s=replace(path.read_text(), 'pub struct ValueNet {','''pub struct ValueNet {
    #[serde(skip)]
    pub(crate) graph: Option<std::sync::Arc<crate::graph::ValueView>>,''')
    s=replace(s,'let mut net = ValueNet {','let mut net = ValueNet { graph:None,')
    s=replace(s,'kind,\n            version: file.version,','graph:None, kind,\n            version: file.version,')
    s=replace(s,'        let y = self.forward(x, root, scaled).0;', '''        if let Some(graph)=&self.graph {
            assert!(!scaled);
            return graph.logit(x,root,&self.scale)
        }
        let y = self.forward(x, root, scaled).0;''')
    s=replace(s,'        let n = self.stride().min(WIDTH);','''        if self.graph.is_some() {
            return pairs.iter().map(|x|self.score(x,hero)).collect()
        }
        let n = self.stride().min(WIDTH);''')
    path.write_text(s)
    path=src/'cli.rs'
    s=replace(path.read_text(),'        [cmd, dir] if cmd == "verify-control" => {','''        [cmd, dir, file] if cmd == "unified-probe" => {
            crate::graph::probe(Path::new(dir),Path::new(file))
        }
        [cmd, dir] if cmd == "verify-control" => {''')
    path.write_text(s)
    if (here/'belief_overlay.py').is_file():
        import belief_overlay
        belief_overlay.apply(src)
    subprocess.run(['rustfmt','--edition','2024',str(src/'graph.rs')],check=True)
