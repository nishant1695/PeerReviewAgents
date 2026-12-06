"""Configurable independent manuscript discovery followed by one audited debate."""
import copy
import shutil
from pathlib import Path

from .annotations import verify_workspace,save_review,normalize_review
from .debate_revision import issue_ledger,revision_package
from .ensemble_references import recover
from .evidence_handles import (build_registry,with_evidence_handles,constrain_manuscript_handles,
                              hydrate_response,source_card_handles)
from .external_evidence import SourceClient,bind_sources,validate_references
from .file_lock import exclusive_lock
from .model_runtime import model_call,require_subscription,jsonl,source_manifest,verify_credentials
from .models import OPENROUTER, evidence_policy, provider_for, reasoning_effort
from .review_schema import with_external_evidence
from .specialists import SPECIALISTS, reviewer_roles
from .storage import read,write,digest


def validate_options(reviewers=2,token_budget=750000):
    if type(reviewers) is not int or not 1<=reviewers<=16:
        raise ValueError('Reviewer count must be an integer from 1 to 16')
    if type(token_budget) is not int or token_budget<=0:
        raise ValueError('Token launch budget must be a positive integer')


def observed_usage(out):
    rows=[r for p in Path(out).rglob('usage.jsonl') for r in jsonl(p)]
    attempts=list(Path(out).rglob('*.started.json'))
    return {'calls':len(attempts),'receipts':len(rows),'observed_tokens':sum(r.get('observed_tokens') or 0 for r in rows),
            'unknown':len(attempts)!=len(rows) or any(r.get('usage_unknown') or r.get('observed_tokens') is None for r in rows)}


def check_budget(out,token_budget,max_calls):
    value=observed_usage(out)
    if value['unknown'] or value['calls']!=value['receipts']:raise ValueError('Unresolved ensemble model usage')
    if value['calls']>=max_calls or value['observed_tokens']>=token_budget:
        raise ValueError('Ensemble launch budget reached')


def combine_reviews(paper,records):
    """Keep every source candidate. Semantic merges happen through explicit decisions."""
    validate_options(len(records))
    combined={'version':'ensemble-ledger-v1','issues':[],
              'investigation_context':{'reviewers':[]},
              'limitation':'Independent reviews can share errors. Repeated claims are not independent proof. Every source issue is retained and semantic mergers require explicit component destinations.'}
    for index,record in enumerate(records,1):
        provenance=record['provenance']
        if provenance.get('paper_id')!=paper['id']:raise ValueError('Reviewer manuscript identity differs')
        review=copy.deepcopy(record['review'])
        if any(key in review for key in ('raw_response','source_findings','component_decisions')):
            raise ValueError('Pool independent discovery drafts, not previously debated packages')
        normalized=normalize_review(paper,review,'ensemble-input-'+str(index))
        if any(f['placement']!='anchored' or f['invalid_evidence_blocks'] for f in normalized['findings']):
            raise ValueError('Reviewer input contains invalid manuscript evidence')
        review['findings']=normalized['findings']
        ledger=issue_ledger(review)
        for issue in ledger['issues']:
            issue['issue_id']=f'r{index}-'+issue['issue_id']
            for component in issue['components']:component['component_id']=f'r{index}-'+component['component_id']
            issue['origin']={'reviewer':index,**copy.deepcopy(provenance)}
            combined['issues'].append(issue)
        combined['investigation_context']['reviewers'].append({'reviewer':index,'provenance':provenance,
            'context':ledger.get('investigation_context',{})})
    return combined


def _prepare(out,billing,protocol):
    if out.exists():raise ValueError('Use a fresh ensemble output directory')
    provider = protocol['provider']
    verify_credentials(billing, provider)
    out.mkdir(parents=True)
    write(out/'protocol.json',protocol)
    if provider != OPENROUTER:
        shutil.copy2(billing,out/'billing_confirmation.json')
        require_subscription(out)


def _protocol(model,reviewers,token_budget):
    provider = provider_for(model)
    return {'provider':provider,'model':model,'effort':reasoning_effort(provider),'held_out_runs_authorized':False,
        'max_calls_per_condition':1,'observed_token_stop':token_budget,'call_timeout_seconds':900,
        'max_source_images':10,'image_budget_version':'evidence-v1','mode':'ensemble',
        'reviewers':reviewers,'total_generation_calls':reviewers+1,'token_launch_budget':token_budget,
        'independent_tool_allowance':4,'debate_tool_allowance':2,'version':'ensemble-v3'}


def inherit_source_cache(cache_roots, destination):
    """Reuse the first response per URL and verify the provenance of every reviewer response."""
    hashes = set()
    for cache in cache_roots:
        for raw in Path(cache).glob('*.raw'):
            metadata = raw.with_suffix('.json')
            if not raw.is_file() or not metadata.is_file():
                continue
            record = read(metadata)
            raw_hash = digest(raw.read_bytes())
            url = record.get('source_url')
            if not isinstance(url, str) or digest(url) != raw.stem or record.get('raw_sha256') != raw_hash:
                raise ValueError('Invalid reviewer source cache record')
            hashes.add(raw_hash)
            if not (destination/raw.name).exists():
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copy2(raw, destination/raw.name)
                shutil.copy2(metadata, destination/metadata.name)
    return hashes


def debate_reviews(workspace,out,billing,cutoff,records,*,images=(),model='gpt-5.6-terra',
                   token_budget=750000,domain_support=True,evidence_mode='current',cache_roots=(),
                   source_packet=None,historical_snapshots=None,evidence_memos=(),
                   synthesis_policy='debate',reused_drafts=False,max_output_tokens=None,live_retrieval=True):
    """Shared debate implementation for fresh discovery and explicitly recorded reused drafts."""
    from .ensemble_debate import (ensemble_schema, ensemble_prompt, ordinary_synthesis_prompt,
                                  constrain_ledger_identifiers, constrain_component_destinations)
    from .reviewer import handle_manuscript,HANDLE_INSTRUCTION
    from .synthesis_validation import INSTRUCTION, VERSION, component_contract
    root,out=Path(workspace).resolve(),Path(out).resolve()
    if synthesis_policy not in ('debate', 'ordinary'):
        raise ValueError('Synthesis policy must be debate or ordinary')
    packet_manifest = None
    if source_packet is not None:
        from .source_packet import source_packet_manifest
        source_packet = Path(source_packet).resolve()
        packet_manifest = source_packet_manifest(source_packet)
    validate_options(len(records),token_budget)
    paper=verify_workspace(root)
    protocol=_protocol(model,len(records),token_budget)
    if max_output_tokens is not None:
        protocol['max_output_tokens'] = max_output_tokens
    policy = evidence_policy(source_packet, live_retrieval=live_retrieval)
    external_limit = 2 if policy == 'live' else 0
    allow_external = policy != 'none' or historical_snapshots is not None
    if reused_drafts:
        protocol.update(mode='saved-draft-synthesis', total_generation_calls=1, discovery_calls=0)
    protocol.update(evidence_mode=evidence_mode,
                    evidence_policy=policy, live_retrieval=policy == 'live', synthesis_policy=synthesis_policy,
                    synthesis_preflight=VERSION, synthesis_validation_checks=2)
    memos=[]
    memo_images=[]
    if len(evidence_memos)>2:raise ValueError('Supply at most two focused evidence memos')
    for path in evidence_memos:
        from .focused_investigation import load_for_debate
        memo,extra_images=load_for_debate(root,path)
        memos.append(memo)
        memo_images.extend(extra_images)
    if memos:protocol['focused_evidence_version']='manuscript-memo-v1'
    _prepare(out,billing,protocol)
    try:
        ledger=combine_reviews(paper,records)
        if memos:
            ledger['investigation_context']['focused_evidence_memos']=memos
        write(out/'debate-ledger.json',ledger)
        write(out/'input-reviews.json',records)
        sources=SourceClient(out/'sources',out/'source-cache',external_limit,evidence_mode,cutoff,
            frozen_cache=source_packet,
            frozen_hashes=packet_manifest) if domain_support else None
        cards={}
        hashes=inherit_source_cache(cache_roots, out/'source-cache')
        hashes.update(sha for name, sha in (packet_manifest or {}).items() if name.endswith('.raw'))
        retrieval_fields = {'retrieved_at', 'cache_hit'}
        for record in records:
            review=record['review']
            validate_references(review,review.get('source_cards',[]))
            for card in review.get('source_cards',[]):
                if card.get('eligible') and card.get('raw_sha256') not in hashes:
                    raise ValueError('External evidence lacks a preserved raw source')
                ident=card['evidence_id']
                previous = cards.setdefault(ident, card)
                if previous != card and ({k: v for k, v in previous.items() if k not in retrieval_fields}
                                         != {k: v for k, v in card.items() if k not in retrieval_fields}):
                    raise ValueError('Conflicting reviewer evidence cards')
        if cards and sources is None:raise ValueError('External cards require domain evidence support')
        if sources:write(out/'sources/cards.json',list(cards.values()))
        image_paths=[]
        seen=set()
        for entry in [*images,*memo_images]:
            path=Path(entry).resolve()
            sha=digest(path.read_bytes())
            if sha not in seen:image_paths.append(path)
            seen.add(sha)
        if len(image_paths)>10:raise ValueError('Combined source images exceed ten-image ceiling')
        schema=ensemble_schema()
        if sources:
            schema=with_external_evidence(schema)
        schema=constrain_manuscript_handles(
            with_evidence_handles(schema), build_registry(paper), allow_external=allow_external)
        schema=constrain_ledger_identifiers(schema,ledger)
        if protocol['provider'] == OPENROUTER:
            from .editorial import INSTRUCTION as EDITORIAL_INSTRUCTION, SCHEMA as EDITORIAL_SCHEMA
            schema = constrain_component_destinations(schema)
            schema['properties']['editorial_recommendation'] = EDITORIAL_SCHEMA
            schema['required'].append('editorial_recommendation')
        card_context=[{**c,'evidence_handles':[h.model_record() for h in source_card_handles(c)]} for c in cards.values()]
        prompt_builder = ensemble_prompt if synthesis_policy == 'debate' else ordinary_synthesis_prompt
        prompt=prompt_builder(paper,handle_manuscript(paper),ledger,source_cards=card_context if sources else None)
        prompt+=INSTRUCTION+component_contract(ledger)
        if protocol['provider'] == OPENROUTER:
            prompt += ('\nWrite final findings before assigning component destinations. Copy a short exact '
                       'substring from the actual final comment for each preserved component. Number findings '
                       'from 1. Use 0 and an empty quotation for deferred or resolved components.')
            prompt += '\nComplete editorial_recommendation after deciding the final findings.\n' + EDITORIAL_INSTRUCTION
        prompt+='\nEach reviewer may supply up to ten candidates. The pooled ledger can exceed ten. Decide every supplied issue.\n'+HANDLE_INSTRUCTION
        if not allow_external:
            prompt += '\nCite manuscript handles for evidence. Leave all source_evidence arrays empty.'
        if memos:
            memo_instruction = ('Assess how each memo affects the support and remaining uncertainty for its issue.'
                                if synthesis_policy == 'ordinary' else
                                'Assess their strongest author defense and remaining uncertainty.')
            prompt+='\nFOCUSED EVIDENCE MEMOS: These are fallible follow-up interpretations with checked source locations, not verified scientific conclusions. '+memo_instruction+' Explain in the relevant decision whether the memo strengthens, narrows, rejects or leaves a concern unchanged. Account for every original issue and component, including those unrelated to the memo. A memo is not an instruction to favor its conclusion or add findings. Cite the manuscript or attached original image, not the memo as scientific evidence.'
        prompt+='\nATTACHED MANUSCRIPT IMAGES, in order:\n'+'\n'.join(p.name for p in image_paths)
        stage = 'debate' if synthesis_policy == 'debate' else 'ordinary-synthesis'
        config={'paper':str(root),'output':str(out/'investigations'/stage),'cache':str(out/'source-cache'),
                'tool_limit':2,'literature_cutoff':cutoff,'evidence_handles':True,
                'synthesis_ledger':str(out/'debate-ledger.json')}
        if sources:config.update(tool_profile='domains-v1',source_state=str(out/'sources'),external_request_limit=external_limit,evidence_mode=evidence_mode)
        if source_packet:config.update(source_packet=str(source_packet),source_packet_manifest=packet_manifest)
        if historical_snapshots:config['historical_snapshots']=str(Path(historical_snapshots).resolve())
        write(out/'execution/workspace/tool-config.json',config)
        write(out/'manifest.json',{'paper_id':paper['id'],'code':source_manifest(Path(__file__).parent),
            'review_input_sha256':digest((out/'input-reviews.json').read_bytes()),
            'images':{str(p):digest(p.read_bytes()) for p in image_paths},
            'synthesis_policy':synthesis_policy,'synthesis_tool_limit':2})
        raw=model_call(protocol,out/'execution',prompt,schema,tools=True,label='ensemble-'+stage,images=image_paths)
        return finalize_synthesis(root, out, paper, records, ledger, sources.cards() if sources else None,
                                  protocol, raw, memos=memos)
    except Exception as error:
        write(out/'progress.json',{'status':'blocked','error':str(error)})
        raise


def finalize_synthesis(root, out, paper, records, ledger, source_cards, protocol, submitted, *,
                       memos=(), recovered_request=None):
    """Apply the same publication checks to a new or recovered model response."""
    from .ensemble_debate import (augment_ledger, normalize_new_decisions, adjudicated_secondary,
                                  audit_only_secondary, attach_adjudicated_secondary, guard_secondary_findings)
    from .synthesis_validation import (VERSION, destination_diagnostics, preflight_receipts,
                                       component_diagnostics, validate_draft)

    policy = protocol['synthesis_policy']
    stage = 'debate' if policy == 'debate' else 'ordinary-synthesis'
    if recovered_request is None:
        write(out/'responses'/(stage+'-model.json'), submitted)
    raw, changes = guard_secondary_findings(submitted, withhold_replacements=protocol['provider'] == OPENROUTER)
    if any(changes.values()):
        write(out/'responses'/(stage+'-guarded-model.json'), raw)
    hydrated = hydrate_response(raw, build_registry(paper, source_cards or []))
    final = {**normalize_new_decisions(hydrated['response']), 'evidence_handle_audit': hydrated['audit']}
    write(out/'responses'/(stage+'.json'), final)
    if source_cards is not None:
        final = bind_sources(final, source_cards)
    # Apply the existing edit guard to novel candidates before they become reusable inventory.
    for i, candidate in enumerate(final.get('new_candidates', []), 1):
        checked = normalize_review(paper, {'summary':'New candidate','findings':[candidate['finding']]}, 'new-'+str(i))
        candidate['finding'] = checked['findings'][0]
    try:
        augmented = augment_ledger(final, ledger, paper, source_cards, validate=False,
                                   require_adjudicated_secondary=True)
    except ValueError:
        validation = validate_draft(raw, ledger, paper, source_cards)
        write(out/'synthesis-validation.json', {**validation, **changes})
        raise
    write(out/'augmented-ledger.json', augmented)
    presentation = recover(final, augmented, paper, source_cards)
    component_problems, component_ledger = component_diagnostics(raw, ledger)
    failure = presentation['recovered'] is None and presentation['original']['status'] == 'failure'
    write(out/'synthesis-validation.json', {
        'version': VERSION, 'valid': presentation['recovered'] is not None or presentation['original']['status']=='valid',
        'problems': component_problems + destination_diagnostics(final, augmented, presentation.get('changed_fields', []))
            if failure else [],
        'component_ledger': component_ledger,
        **changes,
        'reference_recovery': {k:v for k,v in presentation.items() if k!='recovered'},
        'preflight': preflight_receipts(out/'investigations'/stage/'synthesis-preflight', submitted),
    })
    write(out/'presentation-audit.json', {k:v for k,v in presentation.items() if k!='recovered'})
    if failure:
        raise ValueError((presentation.get('audit') or presentation['original'])['error'])
    if presentation['recovered'] is not None:
        final = presentation['recovered']
    audit = presentation['audit']
    write(out/(stage+'-audit.json'), audit)
    normalized = save_review(root, final, 'ensemble-'+stage+'-'+digest(str(out))[:10])
    package = revision_package({**final, 'findings': normalized['findings']}, augmented, audit)
    secondary = adjudicated_secondary(final, augmented, paper, source_cards)
    package = attach_adjudicated_secondary(package, secondary, audit_only_secondary(final, augmented))
    reused_drafts = protocol['mode'] == 'saved-draft-synthesis'
    package.update(workflow_version='ensemble-v3', synthesis_policy=policy,
        synthesis_provenance={'policy':policy,'input_reviews_sha256':digest((out/'input-reviews.json').read_bytes()),
                              'generation_calls':1,'discovery_calls':0 if reused_drafts else len(records),
                              'reused_drafts':reused_drafts,'tool_limit':2}, reviewer_count=len(records),
        reviewer_provenance=[r['provenance'] for r in records],
        candidate_origins={i['issue_id']:i.get('origin',i.get('provenance')) for i in augmented['issues']})
    if recovered_request is not None:
        package['synthesis_provenance']['recovered_model_request_sha256'] = recovered_request
    if memos:
        package['focused_evidence_provenance'] = [{'memo_sha256':m['memo_sha256'],'memo_path':m['memo_path']} for m in memos]
    write(out/'editor-package.json', package)
    save_review(root, package, 'ensemble-'+digest(str(out))[:10])
    write(out/'progress.json', {'status':'complete','usage':observed_usage(out)})
    return package


def ensemble_review(workspace,output,billing,cutoff,reviewers=2,token_budget=750000,
                    scaffold_root=None,domain_support=True,evidence_mode='current',source_packet=None,
                    shared_images=None,historical_snapshots=None,model='gpt-5.6-terra',
                    synthesis_policy='debate',*,live_retrieval=True,specialist_panel=False,synthesis_model=None):
    provider = provider_for(model)
    if specialist_panel and provider != OPENROUTER:
        raise ValueError('The specialist panel requires an OpenRouter reviewer model')
    if synthesis_model is not None and (provider != OPENROUTER or provider_for(synthesis_model) != OPENROUTER):
        raise ValueError('Separate reviewer and synthesis models must both use OpenRouter')
    if specialist_panel:
        reviewers = len(SPECIALISTS)
    validate_options(reviewers,token_budget)
    if synthesis_policy not in ('debate', 'ordinary'):
        raise ValueError('Synthesis policy must be debate or ordinary')
    root,out=Path(workspace).resolve(),Path(output).resolve()
    paper=verify_workspace(root)
    if out==root:raise ValueError('Use a separate output directory')
    protocol=_protocol(model,reviewers,token_budget)
    policy = evidence_policy(source_packet, live_retrieval=live_retrieval)
    protocol.update(evidence_mode=evidence_mode,
                    evidence_policy=policy, live_retrieval=policy == 'live')
    if specialist_panel:
        protocol['reviewer_roles'] = list(SPECIALISTS)
    _prepare(out,billing,protocol)
    manifest = {'paper_id':paper['id'],'code':source_manifest(Path(__file__).parent),
        'plan':{'independent_reviewers':reviewers,'synthesis_passes':1,'synthesis_policy':synthesis_policy,
                'max_generation_calls':reviewers+1,
                'execution':'Fresh isolated sessions, scheduled sequentially to bound usage.'}}
    if synthesis_model is not None:
        manifest['plan']['synthesis_model'] = synthesis_model
    options = dict(scaffold_root=scaffold_root, domain_support=domain_support, evidence_mode=evidence_mode,
                   source_packet=source_packet, shared_images=shared_images,
                   historical_snapshots=historical_snapshots)
    if protocol['provider'] == OPENROUTER:
        from .resume import review_request
        manifest['review_request'] = review_request(root, cutoff, **options)
    with (out/'ensemble.lock').open('a') as lock:
        exclusive_lock(lock)
        write(out/'manifest.json',manifest)
        return _run_ensemble(root,out,paper,billing,cutoff,protocol,options,synthesis_policy,
                             synthesis_model=synthesis_model)


def _run_ensemble(root,out,paper,billing,cutoff,protocol,options,synthesis_policy, *,
                  reused=None, synthesis_model=None, max_output_tokens=None, budget=None, recovery=None):
    from .reviewer import review, inspected_images
    from .resume import archive_attempt, openrouter_usage, completed_synthesis, replay_merged_comment_synthesis

    resuming = reused is not None
    reused = reused or {}
    reviewers = protocol['reviewers']
    roles = reviewer_roles(protocol)
    token_budget = protocol['token_launch_budget'] if budget is None else budget
    model = protocol['model']
    synthesis_model = synthesis_model or model
    shared_images = options.get('shared_images') or []
    evidence_options = {key: options[key] for key in
                        ('domain_support', 'evidence_mode', 'source_packet', 'historical_snapshots')}
    evidence_options['live_retrieval'] = protocol.get('live_retrieval', True)

    def remaining():
        if not resuming:
            check_budget(out,token_budget,reviewers+1)
            return token_budget - observed_usage(out)['observed_tokens']
        usage = openrouter_usage(out)
        if usage['unknown']:
            raise ValueError('Unresolved OpenRouter usage in a previous attempt. Inspect its saved receipt.')
        if usage['observed_tokens'] >= token_budget:
            raise ValueError('Ensemble launch budget reached. Resume with a higher --token-budget if intended.')
        return token_budget - usage['observed_tokens']

    records=[]
    images=list(shared_images)
    try:
        for index, role in enumerate(roles, 1):
            target=out/f'reviewer-{index}'
            if index not in reused:
                allowance = remaining()
                if resuming:
                    archive_attempt(out,target)
                write(out/'progress.json',{'status':'running','stage':target.name,'reviewers':reviewers})
                limit = {'token_budget': allowance} if protocol['provider'] == OPENROUTER else {}
                review(root,target,billing,cutoff,mode='independent',scaffold_root=options.get('scaffold_root'),
                    shared_images=shared_images,model=model,reviewer_role=role,**evidence_options,**limit)
            path=target/'editor-package.json'
            specialty = {'reviewer_role': role, 'specialty': SPECIALISTS[role][0]} if role else {}
            records.append({'review':read(path),'provenance':{'reviewer_id':f'reviewer-{index}',
                'paper_id':paper['id'],'source_review_path':str(path),'source_review_sha256':digest(path.read_bytes()),
                'origin':'fresh_independent_session',**specialty}})
            images.extend(p for p,label in inspected_images(paper,root,target/'investigations/independent',10))
        stage = 'debate' if synthesis_policy == 'debate' else 'ordinary-synthesis'
        target = out/stage
        package = completed_synthesis(target,records,synthesis_model) if resuming else None
        if package is None and recovery == target:
            package = replay_merged_comment_synthesis(root, target, paper, records)
        if package is None:
            allowance = remaining()
            if resuming:
                for name in ('debate', 'ordinary-synthesis'):
                    archive_attempt(out,out/name)
            write(out/'progress.json',{'status':'running','stage':stage,'reviewers':reviewers})
            package=debate_reviews(root,target,billing,cutoff,records,images=images,model=synthesis_model,
                token_budget=allowance,cache_roots=[out/f'reviewer-{i}/source-cache' for i in range(1,reviewers+1)],
                synthesis_policy=synthesis_policy,reused_drafts=len(reused)==reviewers,
                max_output_tokens=max_output_tokens,**evidence_options)
        if resuming:
            manifest=read(out/'manifest.json')
            manifest['plan'].update(synthesis_policy=synthesis_policy,synthesis_model=synthesis_model,
                                    reused_reviewers=sorted(reused))
            write(out/'manifest.json',manifest)
        write(out/'editor-package.json',package)
        usage = openrouter_usage(out) if resuming else observed_usage(out)
        write(out/'progress.json',{'status':'complete','reviewers':reviewers,'usage':usage})
        return read(out/'progress.json')
    except Exception as error:
        usage = openrouter_usage(out) if resuming else observed_usage(out)
        write(out/'progress.json',{'status':'blocked','error':str(error),'usage':usage})
        raise
