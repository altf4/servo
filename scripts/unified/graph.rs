//! Only view adapters differ. For C both views read the deployed actor's graph weights.
use crate::{
    Result,
    net::{Dense, add, json, relu},
    reader::{Object, Reader},
    value::ValueNet,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

type Node = [f32; 32];

#[derive(Deserialize)]
pub(crate) struct Layer {
    pub kernel: Vec<Node>,
    pub bias: Node,
}

impl From<&Dense<32>> for Layer {
    fn from(x: &Dense<32>) -> Self {
        Layer {
            kernel: x.kernel.clone(),
            bias: x.bias,
        }
    }
}
impl Layer {
    fn run(&self, xs: &[&[f32]]) -> Node {
        let mut out = self.bias;
        let mut i = 0;
        for x in xs {
            for &v in *x {
                if v != 0. {
                    add(&mut out, &self.kernel[i], v)
                }
                i += 1;
            }
        }
        assert_eq!(i, self.kernel.len());
        out
    }
}
#[derive(Deserialize)]
pub(crate) struct Core {
    pub node: Layer,
    pub message: Layer,
    pub global_layer: Layer,
    pub relation: Node,
}

struct State {
    players: [Node; 2],
    ctx: Node,
    sum: Node,
    n: usize,
}
impl Core {
    fn state(&self, rows: [Node; 2]) -> State {
        let players = rows.map(|s| self.node.run(&[&s]).map(relu));
        State {
            ctx: std::array::from_fn(|i| (rows[0][i] + rows[1][i]) * 0.5),
            sum: std::array::from_fn(|i| players[0][i] + players[1][i]),
            players,
            n: 2,
        }
    }
    fn object(&self, state: &State, row: Node, side: usize) -> Node {
        let mut x = self.node.run(&[&row]).map(relu);
        let msg = self
            .message
            .run(&[&x, &state.players[side], &self.relation])
            .map(relu);
        add(&mut x, &msg, 1.);
        x
    }
    fn finish(&self, state: &State) -> (Node, Node) {
        let mean = state.sum.map(|x| x / state.n as f32);
        let global = self
            .global_layer
            .run(&[&state.ctx, &mean, &state.sum.map(|v| v * 0.125)])
            .map(relu);
        (global, mean)
    }
}

#[derive(Deserialize)]
struct Configuration {
    arm: String,
    version: u32,
    reader_core: Option<Core>,
    value_core: Option<Core>,
    reader_players: [Layer; 2],
    reader_object: Layer,
    zone: [Node; 3],
    value_player: Layer,
    value_object: Layer,
    value_scorer: Layer,
    out: Node,
}

pub(crate) struct BeliefView {
    core: Arc<Core>,
    players: [Layer; 2],
    object: Layer,
}
impl BeliefView {
    pub(crate) fn encode(
        &self,
        cards: &[[f32; 64]],
        objects: &[Object],
        direct: &[f32; 27],
    ) -> [f32; 64] {
        let mut st = self
            .core
            .state(self.players.each_ref().map(|l| l.run(&[direct])));
        for &[id, kind, tapped, power, toughness] in objects {
            let mut features = [0.; 14];
            if kind > 10 {
                features[0] = 1.;
                features[kind as usize - 10] = 1.;
            } else {
                features[kind as usize] = 1.;
            }
            features[11] = tapped as f32;
            features[12] = power as f32 / 5.;
            features[13] = toughness as f32 / 5.;
            let side = usize::from(matches!(kind, 2 | 4 | 6 | 7 | 12));
            let node = self.core.object(
                &st,
                self.object.run(&[&cards[id as usize], &features]),
                side,
            );
            add(&mut st.sum, &node, 1.);
            st.n += 1;
        }
        let (g, mean) = self.core.finish(&st);
        let mut out = [0.; 64];
        out[..32].copy_from_slice(&g);
        out[32..].copy_from_slice(&mean);
        out
    }
}
pub(crate) struct ValueView {
    core: Arc<Core>,
    player: Layer,
    object: Layer,
    zone: [Node; 3],
    scorer: Layer,
    out: Node,
}
impl ValueView {
    pub(crate) fn logit<const D: usize>(
        &self,
        x: &[[f32; D]; 2],
        root: usize,
        scale: &[f32],
    ) -> f32 {
        let mut input = [[0.; 192]; 2];
        for (i, row) in x.iter().enumerate() {
            for j in 0..D {
                input[i][j] = (row[j] * scale[j]).clamp(-8., 8.);
            }
        }
        let mut st = self.core.state(
            input
                .each_ref()
                .map(|r| self.player.run(&[&r[..64], &r[184..]])),
        );
        let mut zones = [[0.; 32]; 2];
        for seat in 0..2 {
            for (i, chunk) in input[seat][64..184].chunks_exact(40).enumerate() {
                let mut v = self.object.run(&[chunk]);
                add(&mut v, &self.zone[i], 1.);
                let row = self.core.object(&st, v, seat);
                add(&mut zones[seat], &row, 1.);
            }
        }
        // Sum each seat independently so a swap only reverses one
        // commutative addition, even with large trained activations.
        for (j, x) in st.sum.iter_mut().enumerate() {
            *x += zones[0][j] + zones[1][j];
        }
        st.n += 6;
        let zones = zones.map(|z| z.map(|x| x / 3.));
        let (g, _) = self.core.finish(&st);
        let score = |s: usize| {
            self.scorer
                .run(&[
                    &g,
                    &st.players[s],
                    &zones[s],
                    &st.players[1 - s],
                    &zones[1 - s],
                ])
                .iter()
                .zip(self.out)
                .map(|(x, y)| x.max(0.) * y)
                .sum::<f32>()
        };
        0.5 * (score(root) - score(1 - root))
    }
}

pub(crate) fn attach(
    dir: &Path,
    actor: &crate::actor::Actor,
    reader: &mut Reader,
    value: &mut ValueNet,
) -> Result<()> {
    let path = dir.join("graph.json");
    let meta: serde_json::Value = json(dir.join("manifest.json"))?;
    let declared = meta["files"]["graph.json"].as_str();
    if declared.is_none() && !path.exists() {
        if matches!(meta["rl"]["branch"].as_str(), Some("B" | "C"))
            && meta["rl"]["initialization"] == "scratch"
        {
            return Err("missing unified graph".into());
        }
        return Ok(());
    }
    if Some(crate::assets::digest(&path)?.as_str()) != declared {
        return Err("graph checksum".into());
    }
    let c: Configuration = json(&path)?;
    if c.version != 1 || meta["rl"]["branch"] != c.arm || !value.is_unified() {
        return Err("graph identity".into());
    }
    let (r, v) = match (c.arm.as_str(), c.reader_core, c.value_core) {
        ("B", Some(r), Some(v)) => (Arc::new(r), Arc::new(v)),
        ("C", None, None) => {
            let core = Arc::new(actor.shared_core());
            (core.clone(), core)
        }
        _ => return Err("graph ownership".into()),
    };
    reader.graph = Some(BeliefView {
        core: r,
        players: c.reader_players,
        object: c.reader_object,
    });
    value.graph = Some(Arc::new(ValueView {
        core: v,
        player: c.value_player,
        object: c.value_object,
        zone: c.zone,
        scorer: c.value_scorer,
        out: c.out,
    }));
    Ok(())
}

pub(crate) fn probe(model: &Path, fixture: &Path) -> Result<()> {
    use crate::{
        assets::Loaded,
        reader::{Event, Memory},
    };
    #[derive(Deserialize)]
    struct Case {
        events: Vec<EventRow>,
        board: Vec<Object>,
        size: usize,
        exposed: Vec<u16>,
    }
    type EventRow = Vec<i32>;
    #[derive(Deserialize)]
    struct Fixtures {
        values: Vec<Vec<f32>>,
        reader: Vec<Case>,
    }
    let f: Fixtures = json(fixture)?;
    let a = Loaded::new(&model.join("assets"), &model.join("outcome-v1"))?;
    let mut visible = Vec::new();
    let mut leaves = Vec::new();
    for x in f.values {
        if x.len() != 384 {
            return Err("invalid value input".into());
        }
        let input: [[f32; 192]; 2] =
            std::array::from_fn(|s| std::array::from_fn(|j| x[192 * s + j]));
        let signed = a.models.sampled.signed_visible(&input)?;
        let reversed = a.models.sampled.signed_visible(&[input[1], input[0]])?;
        if (signed + reversed).abs() > 1e-6 {
            return Err("seat complement".into());
        }
        visible.push(signed);
        leaves.push(std::array::from_fn(|s| {
            std::array::from_fn(|j| input[s][j])
        }));
    }
    let batch = a.models.sampled.batch(&leaves, rustmage::Player::P0)?;
    for (i, p) in leaves.iter().enumerate() {
        if batch[i] != a.models.sampled.score(p, rustmage::Player::P0)? {
            return Err("leaf batch".into());
        }
    }
    let mut reader = Vec::new();
    for row in f.reader {
        let events: Vec<Event> = row
            .events
            .into_iter()
            .map(|r| r.try_into().expect("37 event columns"))
            .collect();
        let z = a.belief.net.read(
            &mut Memory::default(),
            &events,
            &row.board,
            row.size,
            &row.exposed,
        )?;
        reader.push(z.to_vec());
    }
    println!(
        "{}",
        serde_json::json!({"visible":visible, "leaf":batch,"reader":reader})
    );
    Ok(())
}
