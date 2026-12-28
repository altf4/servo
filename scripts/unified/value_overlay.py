"""Stage training-time projection traces in an isolated native build."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'unexpected source near {old!r}')
    return s.replace(old, new)


def apply(src):
    if not src.resolve().is_relative_to(Path(os.environ['TMPDIR']).resolve()):
        raise ValueError('patch only a private build')
    path = src / 'leaf.rs'
    s = path.read_text()
    s = replace(s, 'pub struct Projection {', 'pub struct Projection {\n    card_ids: Vec<u16>,')
    s = replace(s, 'for c in Card::catalogue() {',
                'let mut card_ids = vec![0u16; Card::catalogue().len()];\n        for c in Card::catalogue() {')
    s = replace(s, 'if let Some(id) = ids.get(canon) {',
                'if let Some(id) = ids.get(canon) {\n                card_ids[c.index()] = u16::try_from(*id).map_err(|_| "card id")?;')
    s = replace(s, 'Ok(Self { table })', 'Ok(Self { table, card_ids })')
    path.write_text(s + '\n' + HERE.joinpath('views.rs').read_text())
    if (HERE / 'graph_overlay.py').exists() and os.environ.get('UNIFIED_GRAPH_BUILD') == '1':
        import graph_overlay
        graph_overlay.apply(src)


if __name__ == '__main__':
    apply(Path(sys.argv[1]))
