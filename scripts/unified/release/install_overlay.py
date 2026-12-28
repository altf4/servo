"""Extend only the isolated, graph-capable evaluation runtime."""
import os
from pathlib import Path
from receipt import TARGET, SERVO, HERE, check, sha

PROTOCOL='301a601f0625130fad4478d1eebe86232092b8964062b9de018739d2425e8b47'
src=Path('native/belief-search/src')
check(src.resolve().is_relative_to(Path(os.environ['TMPDIR']).resolve()),'must stage in scratch')
protocol=SERVO/'docs/benchmarks/unified-c-2026-12-28/evaluation-protocol.json'
check(sha(protocol)==PROTOCOL,'different promotion protocol')
source=HERE.parent/'pins/evaluation.sha256'
check(sha(source)=='d97d323485e01deae09baf2891ff9b52ea24e2bfea344d550368c2434f1d1ffe','panel inputs')
for line in source.read_text().splitlines():
    expected,name=line.split('  ',1)
    f=(Path(os.environ['RUNTIME']) if name.endswith('.so') else src.parent)/name
    check(sha(f)==expected,'different runtime '+name)

def edit(name,marker,replacement):
    p=src/(name+'.rs')
    s=p.read_text()
    check(s.count(marker)==1, 'unexpected source '+name+' '+marker)
    p.write_text(s.replace(marker,replacement))

edit('control','const UNIFIED:',f'const UNIFIED_C: &str = "{PROTOCOL}";\nconst UNIFIED:')
edit('control','        UNIFIED => Ok(',f'        UNIFIED_C => Ok("{TARGET}"),\n        UNIFIED => Ok(')
edit('control','        assert!(release("control").is_err());',
    f'        assert_eq!(release(UNIFIED_C).unwrap(), "{TARGET}");\n        assert!(release("control").is_err());')
edit('control','    if config != expected','''    if protocol == UNIFIED_C
        && (digest(&root.join("assets/manifest.json"))? != receipt["manifest_sha256"]
            || digest(&root.join("family-decks.json"))? != receipt["catalog"]
            || receipt["schema"] != crate::OBSERVATION_SCHEMA || receipt["rules"] != crate::RULES)
    {
        return Err("Control manifest, catalog or rules mismatch".into());
    }
    if config != expected''')
edit('assets','    Ok(meta)\n}', '''    let graph = dir.join("graph.json");
    if meta["files"].get("graph.json").is_some() || graph.try_exists().map_err(io)?
        || matches!(meta["rl"]["branch"].as_str(), Some("B" | "C"))
    {
        if meta["files"]["graph.json"] != digest(&graph)? {
            return Err("model file mismatch graph.json".into());
        }
    }
    Ok(meta)
}''')
edit('cli','  verify-control RELEASE_DIR','  verify-control RELEASE_DIR\n  verify-control-pair PRIMARY_DIR CONTROL_DIR FOUR_DEALS_JSON')
edit('cli','        [cmd, dir] if cmd == "verify-control" => {','''        [cmd, primary, opponent, deals] if cmd == "verify-control-pair" => {
            crate::control::verify_pair(Path::new(primary), Path::new(opponent), Path::new(deals))
        }
        [cmd, dir] if cmd == "verify-control" => {''')
edit('control','#[cfg(test)]', '''/// Replay a four-start fixture with the same loader used by control_opponent.
pub(crate) fn verify_pair(primary: &Path, other: &Path, file: &Path) -> Result<()> {
    use crate::{panel, schedule::{Catalog, Deal}};
    let primary_id = identity(primary)?;
    let settings: Settings = serde_json::from_value(primary_id["settings"].clone())
        .map_err(|e| e.to_string())?;
    let decks = Catalog::read(&primary.join("family-decks.json"))?;
    let player = crate::rl::load(primary)?;
    let opponent = panel::Opponent::Control(Box::new(Control::load(other)?));
    let deals: Vec<Deal> = read(file)?;
    if deals.len() != 4 { return Err("expected a four-start fixture".into()); }
    for d in &deals {
        let g = panel::game(&player, Some(&opponent), &decks, d, &settings)?;
        println!("{}", json!({"index":g.index, "outcome":g.outcome, "reason":g.reason,
             "transcript":g.transcript, "future_draws":g.future_draws, "actor":g.actor,
             "changed":g.player.changed, "opponent_changes":g.opponent_changes}));
    }
    Ok(())
}

#[cfg(test)]''')
