"""Offline coverage of the OpenRouter route through the evidence-linked engine."""
import json
import shutil
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from peerreviewagents.engine import ensemble_debate, external_evidence, model_runtime, openrouter
from peerreviewagents.engine.api import evidence_registry
from peerreviewagents.engine.__main__ import main
from peerreviewagents.engine.ensemble import observed_usage
from peerreviewagents.engine.reviewer import review
from peerreviewagents.engine.source_packet import source_packet_manifest
from peerreviewagents.engine.specialists import SPECIALISTS
from peerreviewagents.engine.storage import digest, read, write


MODEL = 'publisher/review-model'
KEY = 'test-openrouter-key'
RECOMMENDATION = {'verdict': 'minor_revision', 'rationale': 'The findings require a localized clarification.'}


def mocked_api(monkeypatch, handler):
    client = httpx.Client
    monkeypatch.setenv('OPENROUTER_API_KEY', KEY)
    monkeypatch.setattr(openrouter.httpx, 'Client', lambda **kwargs: client(
        transport=httpx.MockTransport(handler), **kwargs))


def completion(message, finish='stop', model=MODEL):
    return httpx.Response(200, json={
        'id': 'generation', 'model': model + '-20260317', 'provider': 'test',
        'choices': [{'finish_reason': finish, 'message': message}],
        'usage': {'total_tokens': 23},
    })


def tool_call(name, arguments):
    return completion({'role': 'assistant', 'content': None, 'tool_calls': [{
        'id': name + '-1', 'type': 'function',
        'function': {'name': name, 'arguments': json.dumps(arguments)},
    }]}, finish='tool_calls')


def sample_workspace(workspace):
    text = 'The study included twelve samples.'
    paper = {'id': 'sample', 'title': 'Sample paper', 'source_sha256': 'source', 'blocks': [
        {'id': 'b1', 'text': text, 'sha256': digest(text)}],
        'sections': {}, 'assets': [], 'references': [], 'statistics': {'total_words': 5}}
    write(workspace/'paper.json', paper)
    write(workspace/'manifest.json', {'files': {'paper.json': digest((workspace/'paper.json').read_bytes())}})
    return evidence_registry(workspace).handles[0].handle_id


@pytest.mark.skipif(not all(shutil.which(tool) for tool in ('pdftotext', 'pdftoppm')),
                    reason='PDF import and page rendering require Poppler')
@pytest.mark.parametrize('blocked_legacy_stage', [False, True])
def test_openrouter_review_renders_a_pdf_and_runs_synthesis(monkeypatch, tmp_path, blocked_legacy_stage):
    source = Path(__file__).parents[1] / 'fixtures' / 'single-column.pdf'
    workspace, run = tmp_path / 'workspace', tmp_path / 'review'
    main(['import', str(source), str(workspace)])
    handle = evidence_registry(workspace).handles[0].handle_id
    monkeypatch.setattr(model_runtime, 'auth_status',
                        lambda *_: pytest.fail('OpenRouter must not check a subscription login'))
    requests = []

    def respond(request):
        assert str(request.url) == openrouter.ENDPOINT
        assert request.headers['authorization'] == 'Bearer ' + KEY
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload['model'] == MODEL
        assert payload['provider']['require_parameters']
        step = len(requests)
        if step in (3, 6):
            assert 'tools' not in payload
            assert 'response_format' in payload
            assert 'complete, final review' in payload['messages'][-1]['content']
            schema = payload['response_format']['json_schema']['schema']
            finding_schema = schema['properties']['findings']['items']['properties']
            assert finding_schema['source_evidence']['maxItems'] > 0
        else:
            names = {tool['function']['name'] for tool in payload['tools']}
            assert 'view_page' in names
            assert openrouter.EXTERNAL_TOOLS <= names
            assert 'response_format' not in payload
        finding = {
            'title': 'Clarify measurement', 'kind': 'question', 'severity': 'moderate',
            'comment': 'Clarify the measurement procedure.', 'replacement': '',
            'counterevidence': '', 'source_urls': [], 'source_evidence': [],
            'anchor_handle': handle, 'manuscript_evidence_handles': [handle],
        }
        value = {'summary': 'Source-linked review', 'findings': [finding], 'limitations': []}
        if step == 1:
            return tool_call('view_page', {'page': 1})
        if step == 2:
            receipt = json.loads(payload['messages'][-2]['content'])['tool_receipt']
            assert receipt == {'call_index': 1, 'tool': 'view_page'}
            pixels = payload['messages'][-1]['content'][1]['image_url']['url']
            assert pixels.startswith('data:image/png;base64,')
            return completion({'role': 'assistant', 'content': 'Evidence notes after viewing page one.'})
        if step == 3:
            value.update(investigation_summary='Viewed the original page.', discarded_hypotheses=[],
                         tool_checks=[{'question': 'How is measurement described?', 'call_index': 1,
                                       'tool': 'view_page', 'outcome': 'unresolved',
                                       'interpretation': 'Page one leaves the procedure unclear.'}])
        else:
            value['editorial_recommendation'] = RECOMMENDATION
            value.update(new_candidates=[], decisions=[{
                'issue_id': 'r1-issue-1', 'scientific_status': 'supported_clarification',
                'presentation': 'merged', 'strongest_criticism': 'Clarify the procedure.',
                'strongest_author_defense': 'The paper states what was measured.',
                'decisive_question': 'How was the measurement made?',
                'decision_reason': 'Retain the clarification.', 'evidence': [{'evidence_handle': handle}],
                'secondary_finding': {**finding, 'comment': 'Extra standalone wording.'}, 'components': [{
                    'component_id': 'r1-issue-1-part-1', 'treatment': 'preserved',
                    'final_finding_number': 1, 'final_quote': finding['comment'],
                    'reason': 'The request is retained.', 'evidence': [],
                }],
            }])
            if step == 4:
                assert 'validate_synthesis' in names
                assert payload['messages'][1]['content'][1]['image_url']['url'].startswith('data:image/png;')
                return tool_call('validate_synthesis', {'draft_json': json.dumps(value)})
            if step == 5:
                assert json.loads(payload['messages'][-1]['content'])['valid'] is not blocked_legacy_stage
                return completion({'role': 'assistant', 'content': 'The synthesis check is complete.'})
        return completion({'role': 'assistant', 'content': json.dumps(value)})

    mocked_api(monkeypatch, respond)
    argv = ['review', str(workspace), str(run), '--provider', 'openrouter', '--model', MODEL,
            '--reviewers', '1', '--literature-cutoff', '2024-01-01']
    if blocked_legacy_stage:
        def legacy_guard(response, **kwargs):
            return response, {'secondary_replacements_withheld': [], 'merged_secondary_findings_withheld': []}

        with monkeypatch.context() as old:
            old.setattr(ensemble_debate, 'guard_secondary_findings', legacy_guard)
            with pytest.raises(ValueError, match='Only retained secondary concerns'):
                main(argv)
        assert not (run/'REVIEW.md').exists()
        draft = (run/'reviewer-1/editor-package.json').read_bytes()
        raw_path = run/'debate/responses/debate-model.json'
        raw = raw_path.read_bytes()
        audit = run/'debate/synthesis-validation.json'
        blocked = read(audit)
        monkeypatch.delenv('OPENROUTER_API_KEY')
        tampered = read(raw_path)
        write(raw_path, {**tampered, 'summary': 'Altered saved response'})
        with pytest.raises(SystemExit):
            main(['resume', str(run)])
        assert not (run/'REVIEW.md').exists() and len(requests) == 6
        raw_path.write_bytes(raw)
        main(['resume', str(run), '--token-budget', '1'])
        assert (run/'reviewer-1/editor-package.json').read_bytes() == draft
        assert raw_path.read_bytes() == raw
        assert read(run/'debate/synthesis-validation-before-recovery.json') == blocked
        assert read(run/'editor-package.json')['synthesis_provenance']['recovered_model_request_sha256']
    else:
        main(argv)
    assert len(requests) == 6
    assert read(run / 'progress.json')['status'] == 'complete'
    assert read(run / 'protocol.json')['evidence_policy'] == 'live'
    validation = read(run / 'debate/synthesis-validation.json')
    assert validation['valid'] and validation['merged_secondary_findings_withheld'] == ['r1-issue-1']
    assert validation['preflight']['submitted_draft_preflight_passed'] is not blocked_legacy_stage
    assert read(run/'debate/responses/debate-model.json')['decisions'][0]['secondary_finding']
    assert read(run/'debate/responses/debate-guarded-model.json')['decisions'][0]['secondary_finding'] is None
    assert read(run / 'editor-package.json')['findings'][0]['placement'] == 'anchored'
    assert read(run / 'editor-package.json')['editorial_recommendation'] == RECOMMENDATION
    assert 'Clarify the measurement procedure.' in (run / 'REVIEW.md').read_text()
    for suffix in ('md', 'txt'):
        report = (run / f'REVIEW.{suffix}').read_text()
        assert report.count('Editorial recommendation') == 1
        assert 'Minor revision' in report and RECOMMENDATION['rationale'] in report
        assert 'Extra standalone wording.' not in report
    assert observed_usage(run) == {'calls': 2, 'receipts': 2, 'observed_tokens': 138, 'unknown': False}
    assert not list(run.rglob('billing_confirmation.json'))
    assert all(KEY not in path.read_text() for path in run.rglob('*.json'))


@pytest.mark.parametrize('registry_changes', [False, True])
def test_openrouter_ensemble_uses_live_sources_and_preserves_repeat_retrievals(monkeypatch, tmp_path, registry_changes):
    workspace, run = tmp_path/'paper', tmp_path/'run'
    handle = sample_workspace(workspace)
    cutoff = '2024-01-01'
    registry_url = 'https://clinicaltrials.gov/api/v2/studies/NCT01234567'
    registry_args = {'provider': 'clinicaltrials', 'identifier': 'NCT01234567', 'block_id': 'b1'}
    source_requests = []
    other_registry_url = 'https://clinicaltrials.gov/api/v2/studies/NCT12345678'

    def fetch(request, timeout):
        assert 'Authorization' not in request.headers
        url = urlsplit(request.full_url)
        source_requests.append(url.hostname)
        if url.hostname == 'www.ebi.ac.uk':
            assert parse_qs(url.query)['query'] == [f'(measurement methods) AND FIRST_PDATE:[1800-01-01 TO {cutoff}]']
            value = {'hitCount': 2, 'resultList': {'result': [
                {'id': '1', 'title': 'Earlier paper', 'firstPublicationDate': '2023-01-01'},
                {'id': '2', 'title': 'Later paper', 'firstPublicationDate': '2025-01-01'},
            ]}}
        elif request.full_url == registry_url:
            title = 'Updated registered study' if registry_changes and len(source_requests) == 4 else 'Sample registered study'
            value = {'protocolSection': {'identificationModule': {'nctId': 'NCT01234567', 'briefTitle': title}}}
        else:
            assert request.full_url == other_registry_url
            value = {'protocolSection': {'identificationModule': {'nctId': 'NCT12345678', 'briefTitle': 'Related study'}}}
        return BytesIO(json.dumps(value).encode())

    monkeypatch.setattr(external_evidence.urllib.request, 'build_opener',
                        lambda *handlers: SimpleNamespace(open=fetch))
    monkeypatch.setattr(model_runtime, 'auth_status',
                        lambda *_: pytest.fail('OpenRouter must not check a subscription login'))
    stages = {}
    comment = 'Please clarify the sample unit used in the registered study.'

    def respond(request):
        assert str(request.url) == openrouter.ENDPOINT
        assert request.headers['authorization'] == 'Bearer ' + KEY
        payload = json.loads(request.content)
        stage = read(run/'progress.json')['stage']
        step = stages[stage] = stages.get(stage, 0) + 1
        synthesis = stage == 'debate'
        if step == 1:
            assert openrouter.EXTERNAL_TOOLS <= {tool['function']['name'] for tool in payload['tools']}
            if synthesis:
                return tool_call('lookup_source', registry_args)
            return tool_call('search_literature', {'query': 'measurement methods', 'block_id': 'b1'})
        cards = [json.loads(msg['content']) for msg in payload['messages'] if msg['role'] == 'tool']
        if not synthesis and step == 2:
            literature, = cards
            assert literature['eligible'] and literature['evidence_handles']
            assert [hit['title'] for hit in literature['fields']['hits']] == ['Earlier paper']
            assert literature['fields']['excluded_from_returned_page']['after_cutoff'] == 1
            return tool_call('lookup_source', registry_args)
        card = cards[0] if synthesis else cards[-1]
        assert card['fields']['identificationModule']['nctId'] == 'NCT01234567'
        assert card['cache_hit'] is synthesis
        if synthesis:
            assert card['fields']['identificationModule']['briefTitle'] == 'Sample registered study'
            if step == 2:
                return tool_call('resolve_identifier', {'kind': 'nct', 'identifier': 'NCT12345678', 'block_id': 'b1'})
            assert cards[-1]['fields']['fields']['resolved_id'] == 'NCT12345678'
            assert not cards[-1]['cache_hit']
        if 'tools' in payload:
            return completion({'role': 'assistant', 'content': 'Registry and evidence notes.'})
        source = card['evidence_handles'][0]['handle_id']
        finding = {'title': 'Sample unit', 'kind': 'question', 'severity': 'moderate', 'comment': comment,
                   'replacement': '', 'counterevidence': '', 'source_urls': [registry_url],
                   'source_evidence': [{'source_handle': source}], 'anchor_handle': handle,
                   'manuscript_evidence_handles': [handle]}
        value = {'summary': 'Evidence review', 'findings': [finding] if stage != 'reviewer-2' else [], 'limitations': []}
        if synthesis:
            value['editorial_recommendation'] = RECOMMENDATION
            value.update(new_candidates=[], decisions=[{
                'issue_id': 'r1-issue-1', 'scientific_status': 'supported_clarification', 'presentation': 'primary',
                'strongest_criticism': 'The sample unit is unclear.', 'strongest_author_defense': 'A count is given.',
                'decisive_question': 'What was counted?', 'decision_reason': 'Keep the clarification.',
                'evidence': [{'evidence_handle': source}], 'secondary_finding': None, 'components': [{
                    'component_id': 'r1-issue-1-part-1', 'treatment': 'preserved', 'final_finding_number': 1,
                    'final_quote': comment, 'reason': 'The request is retained.', 'evidence': [],
                }],
            }])
        else:
            value.update(investigation_summary='Checked the current registry and literature.', discarded_hypotheses=[],
                         tool_checks=[{'question': 'What study was registered?', 'call_index': 2, 'tool': 'lookup_source',
                                       'outcome': 'narrowed', 'interpretation': 'The registry establishes record identity.'}])
        return completion({'role': 'assistant', 'content': json.dumps(value)})

    mocked_api(monkeypatch, respond)
    main(['review', str(workspace), str(run), '--provider', 'openrouter', '--model', MODEL, '--literature-cutoff', cutoff])
    main(['report', str(run)])

    assert source_requests == ['www.ebi.ac.uk', 'clinicaltrials.gov'] * 2 + ['clinicaltrials.gov']
    assert read(run/'progress.json')['status'] == 'complete'
    first, second = [read(run/f'reviewer-{i}/sources/cards.json') for i in (1, 2)]
    assert (first[-1]['evidence_id'] != second[-1]['evidence_id']) is registry_changes
    assert first[-1]['retrieved_at'] != second[-1]['retrieved_at']
    for i in (1, 2):
        directory = run/f'reviewer-{i}'
        receipt = read(directory/'sources/requests.json')
        assert receipt['limit'] == 6 and len(receipt['requests']) == 2
        assert (directory/'source-cache'/f'{digest(registry_url)}.raw').is_file()
    assert read(run/'debate/protocol.json')['evidence_policy'] == 'live'
    synthesis_receipt = read(run/'debate/sources/requests.json')
    assert synthesis_receipt['limit'] == 2 and len(synthesis_receipt['requests']) == 1
    synthesis_cards = read(run/'debate/sources/cards.json')
    assert {first[-1]['evidence_id'], second[-1]['evidence_id']} <= {card['evidence_id'] for card in synthesis_cards}
    assert read(run/'debate/synthesis-validation.json')['valid']
    finding = read(run/'editor-package.json')['findings'][0]
    assert finding['source_evidence'][0]['evidence_id'] == first[-1]['evidence_id']
    assert all(comment in (run/f'REVIEW.{suffix}').read_text() for suffix in ('md', 'txt'))


@pytest.mark.parametrize('domain_tools', [True, False])
def test_openrouter_frozen_tool_profile_never_falls_back_to_live(monkeypatch, tmp_path, domain_tools):
    workspace, work, packet = (tmp_path/name for name in ('paper', 'work', 'packet'))
    sample_workspace(workspace)
    write(packet/'index.json', {})
    config = {'paper': str(workspace), 'output': str(tmp_path/'investigation'), 'cache': str(tmp_path/'cache')}
    if domain_tools:
        config.update(tool_profile='domains-v1', source_state=str(tmp_path/'sources'), external_request_limit=6,
                      source_packet=str(packet), source_packet_manifest=source_packet_manifest(packet))
    write(work/'tool-config.json', config)

    def unexpected_request(*args, **kwargs):
        pytest.fail('Frozen evidence must never send a live request')

    monkeypatch.setattr(external_evidence.urllib.request, 'build_opener',
                        lambda *handlers: SimpleNamespace(open=unexpected_request))
    monkeypatch.setattr(external_evidence.urllib.request, 'urlopen', unexpected_request)
    server, offered = openrouter.manuscript_tools(work, 'frozen')
    if domain_tools:
        assert openrouter.EXTERNAL_TOOLS <= offered.keys()
        result = server.call('resolve_identifier', {'kind': 'nct', 'identifier': 'NCT01234567', 'block_id': 'b1'})
        assert result['status'] == 'not_in_source_packet'
    else:
        assert not openrouter.EXTERNAL_TOOLS.intersection(offered)


def test_openrouter_keeps_failed_usage_and_does_not_retry(monkeypatch, tmp_path):
    attempts = []

    def respond(request):
        attempts.append(request)
        return completion({'role': 'assistant', 'content': '{"wrong": true}'})

    mocked_api(monkeypatch, respond)
    protocol = {'provider': 'openrouter', 'model': MODEL, 'effort': 'provider-default',
                'max_calls_per_condition': 1, 'observed_token_stop': 1000, 'call_timeout_seconds': 10}
    schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}},
              'required': ['answer'], 'additionalProperties': False}
    for expected in ('did not match the review schema', 'prior attempt failed'):
        with pytest.raises(model_runtime.StudyBlocked, match=expected):
            model_runtime.model_call(protocol, tmp_path, 'Answer the question', schema)
    assert len(attempts) == 1
    row, = model_runtime.jsonl(tmp_path / 'usage.jsonl')
    assert row['observed_tokens'] == 23
    assert row['api_requests'] == 1
    assert not row['ok']


@pytest.mark.parametrize(('failed_stage', 'live'), [('reviewer-2', True), ('debate', False)])
def test_resume_only_runs_unfinished_openrouter_stages(monkeypatch, tmp_path, failed_stage, live):
    workspace, run = tmp_path/'paper', tmp_path/'run'
    handle = sample_workspace(workspace)
    requests = []
    model = 'another/synthesis-model'
    resume = False
    comment = 'Please clarify the sample unit.'

    def respond(request):
        payload = json.loads(request.content)
        stage = read(run/'progress.json')['stage']
        actual = payload['model']
        requests.append((stage, actual, payload['max_tokens']))
        if not resume and stage == failed_stage:
            return httpx.Response(429)
        if 'response_format' not in payload:
            names = {tool['function']['name'] for tool in payload['tools']}
            assert bool(names.intersection(openrouter.EXTERNAL_TOOLS)) is live
            return completion({'role': 'assistant', 'content': 'Evidence notes.'}, model=actual)
        finding = {'title': 'Sample unit', 'kind': 'question', 'severity': 'moderate', 'comment': comment,
                   'replacement': '', 'counterevidence': '', 'source_urls': [], 'source_evidence': [],
                   'anchor_handle': handle, 'manuscript_evidence_handles': [handle]}
        value = {'summary': 'Evidence review', 'findings': [finding], 'limitations': []}
        if stage.startswith('reviewer-'):
            value.update(investigation_summary='Manuscript checked.', discarded_hypotheses=[], tool_checks=[])
        else:
            value['editorial_recommendation'] = RECOMMENDATION
            value.update(new_candidates=[], decisions=[{
                'issue_id': f'r{index}-issue-1', 'scientific_status': 'supported_clarification',
                'presentation': 'primary' if index == 1 else 'supporting',
                'strongest_criticism': 'Sample unit is unclear.', 'strongest_author_defense': 'A count is given.',
                'decisive_question': 'What was counted?', 'decision_reason': 'Keep the clarification.',
                'evidence': [{'evidence_handle': handle}],
                'secondary_finding': None if index == 1 else {**finding, 'replacement': 'Disallowed edit'},
                'components': [{
                    'component_id': f'r{index}-issue-1-part-1',
                    'treatment': 'preserved' if index == 1 else 'deferred',
                    # The provider supplied index zero but copied an exact, unique comment span.
                    'final_finding_number': 0, 'final_quote': comment if index == 1 else '',
                    'reason': 'The wording is grounded.', 'evidence': [],
                }],
            } for index in (1, 2)])
        return completion({'role': 'assistant', 'content': json.dumps(value)}, model=actual)

    mocked_api(monkeypatch, respond)
    with pytest.raises(model_runtime.StudyBlocked, match='HTTP 429'):
        review(workspace, run, None, '2024-01-01', mode='ensemble', model=MODEL, live_retrieval=live)
    first = run/'reviewer-1/editor-package.json'
    original = first.read_bytes()
    if failed_stage == 'debate':
        # Older OpenRouter runs record the original workspace in each reviewer's files.
        manifest = read(run/'manifest.json')
        manifest.pop('review_request')
        write(run/'manifest.json', manifest)
        tampered = read(first)
        tampered['summary'] = 'A modified draft'
        write(first, tampered)
        calls_before = len(requests)
        with pytest.raises(SystemExit) as refused:
            main(['resume', str(run)])
        assert refused.value.code == 1 and len(requests) == calls_before
        first.write_bytes(original)

    resume = True
    calls_before = len(requests)
    main(['resume', str(run), '--synthesis-policy', 'ordinary', '--synthesis-model', model,
          '--synthesis-max-output-tokens', '20000', '--token-budget', '800000'])
    completed = ['reviewer-1', 'reviewer-2'] if failed_stage == 'debate' else ['reviewer-1']
    assert all(stage not in completed for stage, _, _ in requests[calls_before:])
    assert requests[-1] == ('ordinary-synthesis', model, 20000)
    assert original == first.read_bytes()
    assert list((run/'attempts').glob(f'{failed_stage}-*/{failed_stage}/progress.json'))
    stage = run/'ordinary-synthesis'
    assert read(stage/'protocol.json')['live_retrieval'] is live
    audit = read(stage/'synthesis-validation.json')
    assert audit['valid'] and audit['component_ledger']['complete']
    assert audit['secondary_replacements_withheld'] == ['r2-issue-1']
    assert audit['reference_recovery']['changed_fields'][0]['after'] == 1
    assert read(stage/'responses/ordinary-synthesis-model.json')['decisions'][1]['secondary_finding']['replacement']
    assert read(run/'progress.json')['status'] == 'complete'
    assert model in (run/'REVIEW.md').read_text()
    report = run/'REVIEW.txt'
    original_report = report.read_bytes()
    report.unlink()
    monkeypatch.delenv('OPENROUTER_API_KEY')
    calls_before = len(requests)
    main(['resume', str(run)])
    assert report.read_bytes() == original_report
    assert len(requests) == calls_before


def test_recommend_backfills_a_completed_run_and_exports_without_repeating_inference(monkeypatch, tmp_path):
    run = tmp_path / 'run'
    synthesis = run / 'ordinary-synthesis'
    model = 'publisher/editor'
    package = {'summary': 'The unit of analysis requires clarification.', 'synthesis_policy': 'ordinary',
               'findings': [{'title': 'Clarify the unit', 'comment': 'Specify the sample unit.', 'severity': 'minor'}]}
    write(run / 'protocol.json', {'provider': 'openrouter', 'mode': 'ensemble', 'model': MODEL})
    write(run / 'progress.json', {'status': 'complete'})
    write(run / 'editor-package.json', package)
    write(synthesis / 'editor-package.json', package)
    write(synthesis / 'synthesis-validation.json', {'valid': True})
    write(synthesis / 'protocol.json', {'model': model})
    original = (run / 'editor-package.json').read_bytes()
    calls = []

    def respond(request):
        assert str(request.url) == openrouter.ENDPOINT
        assert request.headers['authorization'] == 'Bearer ' + KEY
        payload = json.loads(request.content)
        assert payload['model'] == model and 'tools' not in payload
        assert 'Specify the sample unit.' in json.dumps(payload['messages'])
        schema = payload['response_format']['json_schema']['schema']
        assert schema['properties']['verdict']['enum'] == ['accept', 'minor_revision', 'major_revision', 'reject']
        calls.append(payload)
        if len(calls) == 1:
            return httpx.Response(429)
        if len(calls) == 2:
            return completion({'role': 'assistant', 'content': '{"verdict":"minor_revision","rationale":"A"}'}, model=model)
        return completion({'role': 'assistant', 'content': json.dumps(RECOMMENDATION)}, model=model)

    mocked_api(monkeypatch, respond)
    main(['report', str(run)])
    assert 'Editorial recommendation' not in (run / 'REVIEW.md').read_text()
    with pytest.raises(SystemExit):
        main(['recommend', str(run)])
    assert not (run / 'editorial-recommendation.json').exists()
    with pytest.raises(SystemExit):
        main(['recommend', str(run)])
    assert not (run / 'editorial-recommendation.json').exists()
    main(['recommend', str(run)])
    saved = read(run / 'editorial-recommendation.json')
    assert saved['model'] == model and saved['recommendation'] == RECOMMENDATION
    assert saved['synthesis_sha256'] == digest(original)
    assert (run / 'editor-package.json').read_bytes() == original
    monkeypatch.delenv('OPENROUTER_API_KEY')
    main(['recommend', str(run)])
    main(['report', str(run)])
    assert len(calls) == 3
    for suffix in ('md', 'txt'):
        report = (run / f'REVIEW.{suffix}').read_text()
        assert 'Minor revision' in report and RECOMMENDATION['rationale'] in report

    write(run / 'editor-package.json', {**package, 'summary': 'Changed after recommendation.'})
    main(['report', str(run)])
    assert 'Editorial recommendation' not in (run / 'REVIEW.md').read_text()
    with pytest.raises(SystemExit):
        main(['recommend', str(run)])
    assert len(calls) == 3


@pytest.mark.parametrize('interrupted', [False, True])
def test_specialist_panel_uses_separate_models_and_restores_saved_assignments(monkeypatch, tmp_path, interrupted):
    workspace, run = tmp_path / 'paper', tmp_path / 'run'
    handle = sample_workspace(workspace)
    synthesis_model = 'another/synthesis-model'
    roles = list(SPECIALISTS)
    names = [name for name, _ in SPECIALISTS.values()]
    requests = []
    finding = {'title': 'Sample unit', 'kind': 'question', 'severity': 'moderate',
               'comment': 'Please clarify the sample unit.', 'replacement': '', 'counterevidence': '',
               'source_urls': [], 'source_evidence': [], 'anchor_handle': handle,
               'manuscript_evidence_handles': [handle]}
    monkeypatch.setattr(model_runtime, 'auth_status',
                        lambda *_: pytest.fail('OpenRouter must not check a subscription login'))

    def respond(request):
        assert str(request.url) == openrouter.ENDPOINT
        assert request.headers['authorization'] == 'Bearer ' + KEY
        payload = json.loads(request.content)
        stage = read(run / 'progress.json')['stage']
        model = payload['model']
        requests.append(stage)
        value = {'summary': 'Sample review', 'findings': [finding], 'limitations': []}
        if stage.startswith('reviewer-'):
            index = int(stage.rsplit('-', 1)[1]) - 1
            assert model == MODEL
            prompt = payload['messages'][1]['content'][0]['text']
            assert [name for name in names if f'You are the {name} specialist' in prompt] == [names[index]]
            assert read(run / stage / 'protocol.json')['reviewer_role'] == roles[index]
            if interrupted and stage == 'reviewer-3' and requests.count(stage) == 1:
                return httpx.Response(429)
            if 'response_format' not in payload:
                assert 'search_literature' in {tool['function']['name'] for tool in payload['tools']}
                return completion({'role': 'assistant', 'content': 'Evidence notes.'}, model=model)
            schema = payload['response_format']['json_schema']['schema']
            assert schema['properties']['findings']['maxItems'] == 5
            value.update(findings=[finding] if index == 0 else [], investigation_summary='Manuscript checked.',
                         discarded_hypotheses=[], tool_checks=[])
        else:
            assert stage == 'debate' and model == synthesis_model
            ledger = read(run / stage / 'debate-ledger.json')
            entries = ledger['investigation_context']['reviewers']
            assert [entry['provenance']['reviewer_role'] for entry in entries] == roles
            if 'response_format' not in payload:
                return completion({'role': 'assistant', 'content': 'Synthesis notes.'}, model=model)
            value.update(editorial_recommendation=RECOMMENDATION, new_candidates=[], decisions=[{
                'issue_id': 'r1-issue-1', 'scientific_status': 'supported_clarification', 'presentation': 'primary',
                'strongest_criticism': 'Sample unit is unclear.', 'strongest_author_defense': 'A count is given.',
                'decisive_question': 'What was counted?', 'decision_reason': 'Keep the clarification.',
                'evidence': [{'evidence_handle': handle}], 'secondary_finding': None, 'components': [{
                    'component_id': 'r1-issue-1-part-1', 'treatment': 'preserved', 'final_finding_number': 1,
                    'final_quote': finding['comment'], 'reason': 'The request is retained.', 'evidence': [],
                }],
            }])
        return completion({'role': 'assistant', 'content': json.dumps(value)}, model=model)

    mocked_api(monkeypatch, respond)
    argv = ['review', str(workspace), str(run), '--provider', 'openrouter', '--specialist-panel',
            '--model', MODEL, '--synthesis-model', synthesis_model, '--literature-cutoff', '2024-01-01']
    if interrupted:
        with pytest.raises(model_runtime.StudyBlocked, match='HTTP 429'):
            main(argv)
        completed = run / 'reviewer-1' / 'protocol.json'
        identity = read(completed)
        write(completed, {**identity, 'reviewer_role': roles[1]})
        before = len(requests)
        with pytest.raises(SystemExit):
            main(['resume', str(run)])
        assert len(requests) == before
        write(completed, identity)
        main(['resume', str(run)])
        assert not {'reviewer-1', 'reviewer-2'}.intersection(requests[before:])
    else:
        main(argv)
        main(['report', str(run)])

    assert read(run / 'protocol.json')['reviewer_roles'] == roles
    assert read(run / 'manifest.json')['plan']['synthesis_model'] == synthesis_model
    assert read(run / 'progress.json')['status'] == 'complete'
    assert read(run / 'debate' / 'synthesis-validation.json')['valid']
    package = read(run / 'editor-package.json')
    assert package['reviewer_count'] == 5 and package['editorial_recommendation'] == RECOMMENDATION
    for suffix in ('md', 'txt'):
        report = (run / f'REVIEW.{suffix}').read_text()
        assert '5 specialist reviewers' in report and synthesis_model in report
        assert all(f'Reviewer {index} ({name})' in report for index, name in enumerate(names, 1))
