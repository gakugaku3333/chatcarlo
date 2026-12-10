"""Classify public CLI scenes and translate the two new forms to existing schemas."""
import json
from pathlib import Path

from .physics_sets import ELECTRON, NAME
from .condition import sha256


SEED_TEMPLATE = 'prostate_seed_7field'
WATER_EXAMPLE = 'examples/therapy/water_pdd_ocr.yaml'
SEED_EXAMPLE = 'examples/therapy/prostate_seed_7field_template.yaml'


def _keys(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f'{path or "scene"}: マッピングを指定してください')
    prefix = f'{path}.' if path else ''
    for key in value:
        if key not in required and key not in optional:
            raise ValueError(f'{prefix}{key}: 未知のキー')
    for key in required:
        if key not in value:
            raise ValueError(f'{prefix}{key}: 必須キーがありません')

def _fixed(value, expected, path):
    numbers = isinstance(expected, (int, list))
    elements = value if isinstance(value, list) else [value]
    if value != expected or (numbers and any(type(v) not in (int, float) for v in elements)):
        raise ValueError(f'{path}: {expected} のみ')


def _water(raw):
    _keys(raw, '', ('tally', 'source', 'geometry', 'run'), ('physics',))
    source = raw['source']
    _keys(source, 'source', ('position', 'direction', 'field'), ('spectrum', 'energy_keV'))
    _fixed(source['position'], [0, 0, 130], 'source.position')
    _fixed(source['direction'], [0, 0, -1], 'source.direction')
    field = source['field']
    _keys(field, 'source.field', ('shape', 'size_cm', 'sid_cm'))
    _fixed(field['shape'], 'rect', 'source.field.shape')
    _fixed(field['size_cm'], [10, 10], 'source.field.size_cm')
    _fixed(field['sid_cm'], 100, 'source.field.sid_cm')
    bins = source.get('spectrum')
    if isinstance(bins, list):
        for i, row in enumerate(bins):
            _keys(row, f'source.spectrum[{i}]', ('low_keV', 'high_keV', 'weight'))

    geometry = raw['geometry']
    if not isinstance(geometry, list) or len(geometry) != 1:
        raise ValueError('geometry: 水の箱を1つ指定してください')
    slab = geometry[0]
    fixed = dict(name='water', shape='box', material='water', center=[0, 0, 15],
                 size_cm=[60, 60, 30], lateral='infinite')
    _keys(slab, 'geometry[0]', tuple(fixed))
    for key, expected in fixed.items():
        _fixed(slab[key], expected, f'geometry[0].{key}')
    _keys(raw['run'], 'run', ('histories', 'seed', 'engine'))

    translated = dict(domain='therapy_mv', scoring='pdd_ocr', run=raw['run'],
                      source=dict(field_cm=field['size_cm'], ssd_cm=field['sid_cm']),
                      phantom=dict(material=slab['material'], thickness_cm=slab['size_cm'][2]))
    for key in ('spectrum', 'energy_keV'):
        if key in source:
            translated['source'][key] = source[key]
    if 'physics' in raw:
        _keys(raw['physics'], 'physics', (), ('set',))
        if 'set' in raw['physics']:
            _fixed(raw['physics']['set'], NAME, 'physics.set')
        translated['physics'] = raw['physics']
    return translated


def classify(raw):
    """Return (route, translated scene, legacy) or None for diagnostics."""
    if not isinstance(raw, dict):
        return None
    physics = raw.get('physics')
    if isinstance(physics, dict) and 'specialization' in physics:
        _fixed(physics['specialization'], ELECTRON, 'physics.specialization')
        for key in ('template', 'tally', 'domain'):
            if key in raw:
                raise ValueError(f'physics.specialization / {key}: 混在させられません')
        return 'free', raw, False
    legacy = raw.get('domain') == 'therapy_mv'
    markers = [name for name, present in (
        ('template', 'template' in raw), ('domain', legacy), ('tally', 'tally' in raw)
    ) if present]
    if len(markers) > 1:
        raise ValueError(f'{" / ".join(markers)}: シーンの入口を混在させられません')
    if 'template' in raw:
        _fixed(raw['template'], SEED_TEMPLATE, 'template')
        for key in ('domain', 'scoring', 'geometry'):
            if key in raw:
                raise ValueError(f'template / {key}: 混在させられません')
        scene = {key: value for key, value in raw.items() if key != 'template'}
        return 'seed', dict(scene, domain='therapy_mv', scoring='seed_ratio'), False
    if legacy:
        route = 'seed' if raw.get('scoring') == 'seed_ratio' else 'water'
        return route, raw, True
    if 'tally' in raw:
        _keys(raw['tally'], 'tally', ('kind',))
        _fixed(raw['tally']['kind'], 'pdd_ocr', 'tally.kind')
        return 'water', _water(raw), False
    geometry = raw.get('geometry')
    if isinstance(geometry, list):
        for i, obj in enumerate(geometry):
            if isinstance(obj, dict) and 'lateral' in obj:
                raise ValueError(f'geometry[{i}].lateral: tally.kind: pdd_ocr の水の板でのみ指定できます')
    return None


def reject_run_overrides(argv, route):
    histories = 'run.histories_per_field' if route == 'seed' else 'run.histories'
    keys = {'-n': histories, '--n-histories': histories, '--seed': 'run.seed', '--engine': 'run.engine'}
    for token in argv:
        if token == '--':
            break
        option = token.partition('=')[0]
        if option.startswith('-n') and not option.startswith('--'):
            option = '-n'
        if option in keys:
            raise ValueError(f'{keys[option]}: {option} の代わりに YAML の {keys[option]} に指定してください')


def check_condition_sha(out, condition):
    generation = json.loads((Path(out) / 'generation.json').read_text())
    if generation['condition_sha256'] != sha256(condition):
        raise ValueError('condition_sha256: 生成時の条件 SHA256 と一致しません')
