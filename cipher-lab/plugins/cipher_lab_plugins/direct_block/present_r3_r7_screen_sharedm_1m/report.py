"""Render the Shared-M expansion from the saved aggregate snapshot."""
from __future__ import annotations

from ..present_r3_r7_screen import config as base_config
from ..present_r3_r7_screen import report as shared

_TITLE = 'PRESENT-80 三轮筛错续算至七轮的 Shared-M 百万端点对照'
_MODEL_DESCRIPTION = (
    '创新一单对结构卡 present_card_fresh.model 只接收完整七轮密文对，卡内计算 XOR，'
    '每对输出一个 logit，固定 e20。'
)


def _same_panel_reference(recipe: dict[str, object], name: str,
                          test_digest: str | None) -> dict[str, object]:
    reference = shared._record(recipe.get(name))
    if test_digest is None or reference.get('test_endpoints_sha256') != test_digest:
        raise ValueError(f'{name} must identify the saved TEST panel')
    return reference


def _validate_expansion(recipe: dict[str, object], audit: dict[str, object],
                        screening: dict[str, object]) -> None:
    expected = shared._record(recipe.get('expansion'))
    panel = shared._record(audit.get('expansion'))
    prefixes = shared._record(screening.get('expansion'))
    old_splits = shared._record(expected.get('panel_sha256'))
    old_train = shared._record(expected.get('train_sha256'))
    if (set(panel) != {'old_split_endpoints_sha256', 'append_endpoints_sha256',
                       'append_domain', 'append_candidates'}
            or set(prefixes) != {'old_train_endpoints_sha256'}
            or set(old_splits) != {'train', 'dev', 'test'}
            or set(old_train) != set(base_config.SLOTS)
            or any(shared._public_digest(sha) is None
                   for sha in (*old_splits.values(), *old_train.values()))
            or panel['old_split_endpoints_sha256'] != old_splits
            or prefixes['old_train_endpoints_sha256'] != old_train):
        raise ValueError('invalid Shared-M expansion digest evidence')

    candidates = shared._integer(expected.get('candidates'))
    quota = shared._integer(expected.get('select_per_class'))
    append = shared._integer(expected.get('append_candidates'))
    domain = expected.get('domain')
    split_rows = shared._record(recipe.get('split_rows'))
    if (candidates is None or candidates != shared._integer(recipe.get('train_candidates'))
            or quota is None or quota <= 0 or 2 * quota != split_rows.get('train')
            or append is None or append <= 0 or candidates - append != base_config.TRAIN_CANDIDATES
            or append != shared._integer(panel['append_candidates'])
            or not isinstance(domain, str) or not domain or not domain.isascii()
            or domain == audit.get('split_domain') or domain != panel['append_domain']
            or shared._public_digest(panel['append_endpoints_sha256']) is None):
        raise ValueError('invalid Shared-M append expansion evidence')

    split_digests = shared._record(audit.get('split_endpoints_sha256'))
    if any(split_digests.get(split) != old_splits[split] for split in ('dev', 'test')):
        raise ValueError('Shared-M expansion must retain the saved DEV and TEST panels')


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Require nested expansion and same-panel references on success."""
    mlp = resnet = None
    if saved.get('status') == 'SUCCEEDED':
        recipe = shared._record(saved.get('recipe'))
        summary = shared._record(saved.get('summary'))
        audit = shared._record(summary.get('panel_audit'))
        screening = shared._record(summary.get('screening'))
        _validate_expansion(recipe, audit, screening)
        classes = shared._class_evidence(screening.get('classes'))
        # Every good pair in the baseline prefix is among the first quota good pairs.
        if classes is not None and any(
                counts['selected_overlap']
                < counts['baseline_selected'] - (counts['candidates'] - counts['correct_pairs'])
                for counts in classes.values()):
            raise ValueError('impossible Shared-M prefix overlap')
        _, digest = shared._panel_digests(audit)
        panel_rows = shared._record(audit.get('split_rows'))
        test_rows = shared._integer(panel_rows.get('test'))
        if test_rows is None or test_rows != shared._record(recipe.get('split_rows')).get('test'):
            raise ValueError('saved TEST panel rows disagree with recipe')
        mlp = _same_panel_reference(recipe, 'mlp_reference', digest)
        resnet = _same_panel_reference(recipe, 'resnet_reference', digest)
        # The shared renderer validates their exact schemas and both aggregate arms
        # against the row count it verifies in the current saved TEST result.
    return shared.report_files(
        saved, title=_TITLE, model_description=_MODEL_DESCRIPTION,
        mlp_reference=mlp, resnet_reference=resnet, expanded_train=True,
    )
