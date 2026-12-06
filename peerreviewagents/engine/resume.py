"""Resume an OpenRouter ensemble from its validated on-disk stages."""
import re
import tempfile
from datetime import date
from pathlib import Path

from .annotations import verify_workspace
from .file_lock import exclusive_lock
from .model_runtime import jsonl, model_call, reconcile_receipts, request_identity, source_manifest, usage_row, verify_credentials
from .models import OPENROUTER, provider_for
from .source_packet import source_packet_manifest
from .specialists import reviewer_roles
from .storage import digest, read, write


def review_request(workspace, cutoff, *, scaffold_root, domain_support, evidence_mode,
                   source_packet, shared_images, historical_snapshots):
    """Pin inputs needed to rerun only the missing stages."""
    images = {str(Path(path).resolve()): digest(Path(path).read_bytes()) for path in shared_images or ()}
    return {
        'workspace': str(workspace),
        'workspace_sha256': digest((workspace/'manifest.json').read_bytes()),
        'literature_cutoff': cutoff,
        'scaffold_root': str(Path(scaffold_root).resolve()) if scaffold_root else None,
        'domain_support': domain_support,
        'evidence_mode': evidence_mode,
        'source_packet': str(Path(source_packet).resolve()) if source_packet else None,
        'source_packet_manifest': source_packet_manifest(source_packet) if source_packet else None,
        'shared_images': images,
        'historical_snapshots': str(Path(historical_snapshots).resolve()) if historical_snapshots else None,
        'historical_manifest': source_manifest(Path(historical_snapshots)) if historical_snapshots else None,
    }


def prior_request(run, slots):
    """Read the inputs recorded by the earlier reviewer format."""
    for slot in slots:
        config = slot/'execution/workspace/tool-config.json'
        manifest = slot/'manifest.json'
        if not config.is_file() or not manifest.is_file():
            continue
        saved, inputs = read(manifest), read(config)
        return {
            'workspace': inputs['paper'],
            'workspace_sha256': saved['source_manifest_sha256'],
            'literature_cutoff': saved['protocol']['literature_cutoff'],
            'scaffold_root': None,
            'needs_scaffold': 'scaffold_report_sha256' in saved,
            'domain_support': saved['protocol'].get('domain_version') == 'domains-v1',
            'evidence_mode': saved['protocol'].get('evidence_mode', 'current'),
            'source_packet': inputs.get('source_packet'),
            'source_packet_manifest': saved.get('source_packet'),
            'shared_images': saved.get('shared_images', {}),
            'historical_snapshots': inputs.get('historical_snapshots'),
            'historical_manifest': saved.get('historical_snapshots'),
        }
    raise ValueError(f'No saved manuscript inputs found for {run}')


def verified_inputs(saved, workspace):
    root = Path(workspace or saved['workspace']).resolve()
    paper = verify_workspace(root)
    if digest((root/'manifest.json').read_bytes()) != saved['workspace_sha256']:
        raise ValueError('The manuscript workspace has changed since the review started')
    packet, history = saved['source_packet'], saved['historical_snapshots']
    if packet and source_packet_manifest(packet) != saved['source_packet_manifest']:
        raise ValueError('The frozen source packet changed since the review started')
    if history and source_manifest(Path(history)) != saved['historical_manifest']:
        raise ValueError('The historical snapshot set changed since the review started')
    images = saved['shared_images']
    if any(digest(Path(path).read_bytes()) != sha for path, sha in images.items()):
        raise ValueError('A shared source image changed since the review started')
    options = dict(scaffold_root=saved.get('scaffold_root'), domain_support=saved['domain_support'],
                   evidence_mode=saved['evidence_mode'], source_packet=packet,
                   historical_snapshots=history, shared_images=list(images))
    return root, paper, options


_REJECTED = re.compile(r'^OpenRouter returned HTTP (400|401|402|403|404|429)\.')


def openrouter_usage(run):
    """Count archived attempts and recognize admission failures from older receipts."""
    paths = Path(run)
    attempts = list(paths.rglob('*.started.json'))
    rows = [row for path in paths.rglob('usage.jsonl') for row in jsonl(path)]
    unknown = len(attempts) != len(rows)
    for row in rows:
        tokens = row.get('observed_tokens')
        rejected = not row.get('ok') and _REJECTED.match(row.get('error') or '')
        if type(tokens) is not int or tokens < 0 or (row.get('usage_unknown') and not rejected):
            unknown = True
    return {'calls': len(attempts), 'receipts': len(rows),
            'observed_tokens': sum(row['observed_tokens'] for row in rows
                                   if type(row.get('observed_tokens')) is int),
            'unknown': unknown}


def archive_attempt(run, stage):
    if stage.exists():
        directory = run/'attempts'
        directory.mkdir(exist_ok=True)
        archive = Path(tempfile.mkdtemp(prefix=stage.name+'-', dir=directory))
        stage.rename(archive/stage.name)


def completed_reviewer(slot, protocol, saved, paper, role):
    """Recognize a committed draft, even if the final progress write was interrupted."""
    from .ensemble import combine_reviews

    path = slot/'editor-package.json'
    progress = read(slot/'progress.json') if (slot/'progress.json').is_file() else {}
    if not path.is_file():
        if progress.get('status') == 'complete':
            raise ValueError(f'{slot.name} completed but its saved draft is missing')
        return False
    manifest = read(slot/'manifest.json')
    identity = read(slot/'protocol.json')
    if (identity.get('mode') != 'independent' or identity.get('provider') != OPENROUTER
            or identity.get('model') != protocol['model'] or identity.get('paper_id') != paper['id']
            or identity.get('reviewer_role') != role or manifest['protocol'].get('reviewer_role') != role
            or identity.get('literature_cutoff') != saved['literature_cutoff']
            or manifest.get('source_manifest_sha256') != saved['workspace_sha256']):
        raise ValueError(f'{slot.name} was created from different review inputs')
    guarded = slot/'responses/independent-guarded.json'
    if not guarded.is_file() or guarded.read_bytes() != path.read_bytes():
        raise ValueError(f'{slot.name} saved draft differs from its validated response')
    usage = openrouter_usage(slot)
    if usage['calls'] != 1 or usage['unknown']:
        raise ValueError(f'{slot.name} completed without a resolved usage receipt')
    combine_reviews(paper, [{'review': read(path), 'provenance': {'paper_id': paper['id']}}])
    return True


def completed_synthesis(stage, records, model):
    path = stage/'editor-package.json'
    if not path.is_file():
        return None
    protocol = read(stage/'protocol.json')
    if protocol.get('model') != model:
        return None
    progress = read(stage/'progress.json')
    if progress.get('status') != 'complete':
        return None
    validation = read(stage/'synthesis-validation.json')
    package = read(path)
    inputs = stage/'input-reviews.json'
    prior = read(inputs)
    if (protocol.get('provider') != OPENROUTER or not validation.get('valid') or
            package['synthesis_provenance']['input_reviews_sha256'] != digest(inputs.read_bytes()) or
            not same_review_inputs(prior, records)):
        raise ValueError('Saved synthesis does not match the validated reviewer drafts')
    return package


def same_review_inputs(prior, records):
    return len(prior) == len(records) and all(
        a['review'] == b['review']
        and a['provenance'].get('reviewer_role') == b['provenance'].get('reviewer_role')
        and a['provenance']['source_review_sha256'] == b['provenance']['source_review_sha256']
        for a, b in zip(prior, records))


def merged_comment_stage(run, *, model=None, policy=None, max_output_tokens=None):
    """Find an older blocked synthesis whose raw response contains a merged comment."""
    from .ensemble_debate import UNEXPECTED_SECONDARY_FINDING, guard_secondary_findings

    for kind, name in (('debate', 'debate'), ('ordinary', 'ordinary-synthesis')):
        if policy is not None and kind != policy:
            continue
        stage = run/name
        progress = stage/'progress.json'
        raw = stage/'responses'/f'{name}-model.json'
        state = read(progress) if progress.is_file() else {}
        if (state.get('status') != 'blocked' or state.get('error') != UNEXPECTED_SECONDARY_FINDING
                or not raw.is_file()):
            continue
        protocol = read(stage/'protocol.json')
        if (protocol.get('provider') != OPENROUTER or protocol.get('synthesis_policy') != kind
                or (model is not None and protocol['model'] != model)
                or (max_output_tokens is not None and protocol.get('max_output_tokens') != max_output_tokens)):
            continue
        _, changes = guard_secondary_findings(read(raw))
        if changes['merged_secondary_findings_withheld']:
            return stage
    return None


def replay_merged_comment_synthesis(root, stage, paper, records):
    """Recover a receipted model response and run the full synthesis guards offline."""
    from .ensemble import combine_reviews, finalize_synthesis

    manifest = read(stage/'manifest.json')
    protocol = read(stage/'protocol.json')
    inputs = stage/'input-reviews.json'
    prior = read(inputs)
    ledger = read(stage/'debate-ledger.json')
    if (manifest.get('paper_id') != paper['id'] or manifest.get('review_input_sha256') != digest(inputs.read_bytes())
            or not same_review_inputs(prior, records) or ledger != combine_reviews(paper, prior)):
        raise ValueError('Saved synthesis does not match the validated reviewer drafts')
    execution = stage/'execution'
    usage = openrouter_usage(stage)
    rows = jsonl(execution/'usage.jsonl')
    if usage['calls'] != 1 or usage['unknown'] or len(rows) != 1:
        raise ValueError('Saved synthesis lacks one resolved model receipt')
    row, = rows
    identity = row.get('request_sha256', '')
    if (not isinstance(identity, str) or not re.fullmatch(r'[0-9a-f]{64}', identity)
            or not row.get('ok') or row.get('provider') != OPENROUTER or row.get('model_requested') != protocol['model']):
        raise ValueError('Saved synthesis lacks a matching OpenRouter receipt')
    if usage_row(read(execution/'calls'/f'{identity}.json')) != row:
        raise ValueError('Saved synthesis usage does not match its OpenRouter receipt')
    request = read(execution/'calls'/f'{identity}.request.json')
    images = [Path(path) for path in manifest['images']]
    if (request.get('identity') != identity or any(digest(path.read_bytes()) != manifest['images'][str(path)] for path in images)
            or request_identity(protocol, request['prompt'], request['schema'], True, images, execution/'workspace') != identity):
        raise ValueError('Saved synthesis request or images changed')
    raw = model_call(protocol, execution, request['prompt'], request['schema'], tools=True,
                     label='ensemble-'+stage.name, images=images, recover_only=True)
    if raw != read(stage/'responses'/f'{stage.name}-model.json'):
        raise ValueError('Saved synthesis response differs from its OpenRouter receipt')
    tool_config = read(execution/'workspace/tool-config.json')
    cards = read(stage/'sources/cards.json') if tool_config.get('tool_profile') == 'domains-v1' else None
    previous = stage/'synthesis-validation-before-recovery.json'
    if not previous.exists():
        write(previous, read(stage/'synthesis-validation.json'))
    return finalize_synthesis(root, stage, paper, prior, ledger, cards, protocol, raw, recovered_request=identity)


def resume_ensemble(output, *, workspace=None, synthesis_model=None, synthesis_policy=None,
                    max_output_tokens=None, token_budget=None):
    """Reuse completed OpenRouter stages and publish both report formats."""
    from .ensemble import _run_ensemble, validate_options
    from .run_report import find_workspace, write_reports

    run = Path(output).resolve()
    if not (run/'manifest.json').is_file() or not (run/'protocol.json').is_file():
        raise ValueError('Resume requires an existing ensemble run folder')
    with (run/'ensemble.lock').open('a') as lock:
        exclusive_lock(lock)
        protocol, manifest = read(run/'protocol.json'), read(run/'manifest.json')
        if protocol.get('provider') != OPENROUTER or protocol.get('mode') != 'ensemble':
            raise ValueError('Resume supports OpenRouter evidence-linked ensemble runs')
        progress = read(run/'progress.json') if (run/'progress.json').is_file() else {}
        if progress.get('status') == 'complete':
            if not (run/'editor-package.json').is_file():
                raise ValueError('The complete run is missing its final review')
            saved_workspace = manifest.get('review_request', {}).get('workspace')
            paths = write_reports(run, workspace or saved_workspace or find_workspace(run))
            return {**progress, 'reports': {kind: str(path) for kind, path in paths.items()}}
        reviewers = protocol['reviewers']
        budget = protocol['token_launch_budget'] if token_budget is None else token_budget
        validate_options(reviewers, budget)
        model = synthesis_model or manifest['plan'].get('synthesis_model') or protocol['model']
        if provider_for(model) != OPENROUTER:
            raise ValueError('Synthesis must use an OpenRouter model')
        policy = synthesis_policy or manifest['plan']['synthesis_policy']
        if policy not in ('debate', 'ordinary'):
            raise ValueError('Synthesis policy must be debate or ordinary')
        if max_output_tokens is not None and (type(max_output_tokens) is not int or max_output_tokens <= 0):
            raise ValueError('Synthesis output tokens must be a positive integer')
        slots = [run/f'reviewer-{i}' for i in range(1, reviewers+1)]
        roles = reviewer_roles(protocol)
        saved = manifest.get('review_request') or prior_request(run, slots)
        date.fromisoformat(saved['literature_cutoff'])
        root, paper, options = verified_inputs(saved, workspace)
        if manifest['paper_id'] != paper['id']:
            raise ValueError('The workspace belongs to a different manuscript')
        for execution in {path.parent.parent for path in run.rglob('*.started.json')}:
            reconcile_receipts(execution)
        reused = {index for index, (slot, role) in enumerate(zip(slots, roles), 1)
                  if completed_reviewer(slot, protocol, saved, paper, role)}
        if saved.get('needs_scaffold') and len(reused) != reviewers:
            raise ValueError('This earlier run did not record the Scaffold path for missing reviewers')
        recovery = None
        if len(reused) == reviewers and root == Path(saved['workspace']).resolve():
            recovery = merged_comment_stage(run, model=synthesis_model, policy=synthesis_policy,
                                            max_output_tokens=max_output_tokens)
        if recovery is None:
            verify_credentials(None, OPENROUTER)
        else:
            saved_protocol = read(recovery/'protocol.json')
            model, policy = saved_protocol['model'], saved_protocol['synthesis_policy']
        status = _run_ensemble(root, run, paper, None, saved['literature_cutoff'],
                               protocol, options, policy, reused=reused, synthesis_model=model,
                               max_output_tokens=max_output_tokens, budget=budget, recovery=recovery)
        paths = write_reports(run, root)
        return {**status, 'reused_reviewers': sorted(reused),
                'reports': {kind: str(path) for kind, path in paths.items()}}
