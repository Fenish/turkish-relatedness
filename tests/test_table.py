import json
import subprocess
import sys

import numpy as np
import pytest

from turkish_relatedness import Table, normalize, load
from turkish_relatedness.__main__ import main

# calibration knots of the v1 release (score -> percent)
KNOTS = [[0.0113, 1], [0.588, 40], [0.854, 52], [0.9814, 78], [0.9886, 95], [0.9999, 99]]
WORDS = ['çay', 'fincan', 'hayvan', 'veteriner', 'avlanmak', 'bozuk', 'para', 'kayak', 'kazak', 'ılık', 'iğne']
ROWS = {  # word -> [(neighbor, score)], descending
    'çay': [('fincan', 0.9992), ('ılık', 0.30)],
    'fincan': [('çay', 0.9990), ('para', 0.02)],
    'hayvan': [('veteriner', 0.9959), ('avlanmak', 0.9568)],
    'veteriner': [('hayvan', 0.99), ('iğne', 0.5)],
    'avlanmak': [('hayvan', 0.90), ('kayak', 0.01)],
    'bozuk': [('para', 0.7389), ('kayak', 0.05)],
    'para': [('bozuk', 0.60), ('fincan', 0.02)],
    'kayak': [('kazak', 0.181), ('avlanmak', 0.01)],
    'kazak': [('kayak', 0.10), ('ılık', 0.01)],
    'ılık': [('çay', 0.30), ('kazak', 0.01)],
    'iğne': [('veteriner', 0.5), ('çay', 0.001)],
}


@pytest.fixture
def table_dir(tmp_path):
    at = {w: i for i, w in enumerate(WORDS)}
    ids = np.array([[at[n] for n, _ in ROWS[w]] for w in WORDS], '<i4')
    sc = np.array([[s for _, s in ROWS[w]] for w in WORDS], '<f4')
    (tmp_path / 'words.txt').write_text('\n'.join(WORDS) + '\n', encoding='utf8')
    ids.tofile(tmp_path / 'ids.i32')
    sc.tofile(tmp_path / 'score.f32')
    meta = {'format': 'turkish-relatedness/1', 'n': len(WORDS), 'k': 2, 'threshold_score': 0.588, 'threshold_pct': 40,
            'knots': KNOTS}
    (tmp_path / 'meta.json').write_text(json.dumps(meta), encoding='utf8')
    return str(tmp_path)


def test_published_examples(table_dir):
    t = load(table_dir)
    assert t.relatedness('çay', 'fincan') == 97
    assert t.relatedness('hayvan', 'veteriner') == 96
    assert t.relatedness('hayvan', 'avlanmak') == 68
    assert t.relatedness('bozuk', 'para') == 46
    assert t.relatedness('kayak', 'kazak') == 25
    assert t.relatedness('kayak', 'kazak') < t.threshold


def test_symmetric_takes_higher_row(table_dir):
    t = Table(table_dir)
    assert t.relatedness('fincan', 'çay') == t.relatedness('çay', 'fincan')
    assert t.score('para', 'bozuk') == pytest.approx(0.7389, abs=1e-6)


def test_missing_pair_and_unknown_word(table_dir):
    t = Table(table_dir)
    assert t.relatedness('çay', 'kayak') == 0
    assert t.relatedness('çay', 'uzaygemisi') is None
    assert 'çay' in t and 'yok' not in t
    assert t.relatedness('çay', 'çay') == 99


def test_turkish_case_folding(table_dir):
    t = Table(table_dir)
    assert normalize(' ILIK ') == 'ılık'
    assert normalize('İĞNE') == 'iğne'
    assert t.relatedness('ÇAY', 'Fincan') == 97
    assert t.relatedness('İğne', 'veteriner') == t.relatedness('iğne', 'veteriner')


def test_neighbors(table_dir):
    t = Table(table_dir)
    assert t.neighbors('hayvan', 2) == [('veteriner', 96), ('avlanmak', 68)]
    assert t.neighbors('hayvan', 1) == [('veteriner', 96)]
    assert t.neighbors('yok') == []


def test_monotonic_calibration(table_dir):
    t = Table(table_dir)
    pct = [t.percent(s) for s in np.linspace(0.0, 1.0, 201)]
    assert pct == sorted(pct)
    assert pct[0] == 1 and pct[-1] == 99
    assert t.percent(0.588) == 40


def test_bad_format(tmp_path):
    (tmp_path / 'meta.json').write_text('{"format": "other"}', encoding='utf8')
    with pytest.raises(ValueError):
        Table(str(tmp_path))


def test_cli(table_dir, capsys):
    assert main([table_dir, 'çay', 'fincan']) == 0
    assert capsys.readouterr().out.strip() == '97\trelated'
    assert main([table_dir, 'hayvan', '-k', '1']) == 0
    assert capsys.readouterr().out.strip() == '96  veteriner'
    assert main([table_dir, 'çay', 'yokkelime']) == 1


def test_cli_module(table_dir):
    r = subprocess.run([sys.executable, '-m', 'turkish_relatedness', table_dir, 'kayak', 'kazak'],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == '25\tunrelated'
