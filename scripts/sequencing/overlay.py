"""Extend digest-verified Control to log an immutable pre-action value on each real decision."""
from pathlib import Path
import sys

src = Path(sys.argv[1])

def change(name, old, new):
    f = src / (name + '.rs')
    s = f.read_text()
    if s.count(old) != 1:
        raise ValueError((name, old))
    f.write_text(s.replace(old,new))

change('live', 't.commit(&menu, j, a.player.stats.attempts.last())?;', '''// Use only the immutable pre-dispatch acting observation.
                        if a.assets.models.sampled.is_unified() && t.has_draw() {
                            t.baseline(Models(Arc::clone(a.assets)).ppo_value(&real)?)?;
                        }
                        t.commit(&menu, j, a.player.stats.attempts.last())?;''')
