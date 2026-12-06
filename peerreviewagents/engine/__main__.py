"""Command line for the evidence-linked review engine.

``python -m peerreviewagents.engine <command>`` and the engine commands of the
``peerreview`` entry point share this parser.
"""
import argparse
from pathlib import Path

from .models import DEFAULT_MODELS, OPENROUTER, PROVIDERS, provider_for
from .storage import read

MODEL_HELP=('Exact model ID. OpenRouter requires publisher/model. Subscription defaults: '+
            ', '.join(f'{model} for {provider}' for provider,model in DEFAULT_MODELS.items())+'.')

COMMANDS = ('import', 'verify', 'add-review', 'result-map', 'review', 'resume', 'investigate',
            'confirm-billing', 'recommend', 'report', 'checks')


def add_model_arguments(parser):
    parser.add_argument('--provider',choices=PROVIDERS,help='Model transport (default codex)')
    parser.add_argument('--model',help=MODEL_HELP)


def openrouter_model_id(value):
    try:
        if provider_for(value) == OPENROUTER:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected an exact OpenRouter model ID in publisher/model format')


def resolve_model(parser,args):
    """Fill the provider default and reject a model that belongs to another provider."""
    if args.provider == OPENROUTER and args.model is None:
        parser.error('--provider openrouter requires --model publisher/model')
    if args.model is None:
        args.model=DEFAULT_MODELS[args.provider or 'codex']
    try:
        provider = provider_for(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    if args.provider and provider!=args.provider:
        parser.error(f'{args.model} is not a {args.provider} model')
    if provider != OPENROUTER:
        if args.command == 'review' and (args.specialist_panel or args.synthesis_model is not None):
            parser.error('--specialist-panel and --synthesis-model require an OpenRouter reviewer model')
        if args.billing_confirmation is None:
            parser.error('--billing-confirmation is required for subscription providers')


def add_subcommands(sub):
    """Attach every engine command to an existing argparse subparser group."""
    p=sub.add_parser('import',help='Import a PDF into a manuscript workspace of source blocks')
    p.add_argument('pdf')
    p.add_argument('output')
    p.add_argument('--xml')
    p.add_argument('--title')
    p.add_argument('--source-url',default='')
    p.add_argument('--supplements')
    p=sub.add_parser('verify',help='Verify a manuscript workspace against its manifest')
    p.add_argument('workspace')
    p=sub.add_parser('add-review',help='Normalize and save an external review response')
    p.add_argument('workspace')
    p.add_argument('response')
    p.add_argument('--id',required=True)
    p=sub.add_parser('result-map',help='Map reported results to their source blocks')
    p.add_argument('workspace')
    p.add_argument('--output',required=True)
    p=sub.add_parser('review',help='Run an evidence-linked review using OpenRouter or a subscription')
    p.add_argument('workspace')
    p.add_argument('output')
    p.add_argument('--billing-confirmation',help='Required for Codex and Claude Code subscriptions')
    p.add_argument('--literature-cutoff',required=True,help='Latest eligible publication date, YYYY-MM-DD')
    p.add_argument('--mode',choices=('ensemble','independent','plain','workspace','panel','self-revision'),default='ensemble')
    panel=p.add_mutually_exclusive_group()
    panel.add_argument('--reviewers',type=int,default=2,help='General independent reviewers for ensemble mode, from 1 to 16 (default 2)')
    panel.add_argument('--specialist-panel',action='store_true',help='Use the five specialist reviewers in an OpenRouter ensemble')
    p.add_argument('--token-budget',type=int,default=750000,help='Ensemble observed-token launch ceiling, not a hard cap on a running call')
    add_model_arguments(p)
    p.add_argument('--synthesis-model',type=openrouter_model_id,
                   help='Exact OpenRouter model ID for ensemble synthesis. Defaults to the reviewer model')
    p.add_argument('--source-image',action='append',default=[],help='Original manuscript figure page to attach, at most three')
    p.add_argument('--scaffold-root',help='Use offline advisory checks from this Paper Scaffold checkout')
    p.add_argument('--legacy-tools',action='store_true',help='Use the older fixed tool profile without domain skills')
    p.add_argument('--evidence-mode',choices=('current','historical'),default='current',help='Current records or cutoff-restricted historical evidence')
    p.add_argument('--source-packet',help='Frozen source cache for comparison runs, with live source retrieval disabled')
    p.add_argument('--historical-snapshots',help='Curated, hash-verified registration snapshot directory')
    p=sub.add_parser('resume',help='Continue an OpenRouter ensemble using its finished reviewer drafts')
    p.add_argument('run',help='Existing OpenRouter ensemble output folder')
    p.add_argument('--workspace',help='Original verified workspace, if it has moved')
    p.add_argument('--synthesis-model',help='Exact OpenRouter model ID for synthesis')
    p.add_argument('--synthesis-policy',choices=('debate','ordinary'),help='Override the saved synthesis policy')
    p.add_argument('--synthesis-max-output-tokens',type=int,help='Per-request output token limit for synthesis')
    p.add_argument('--token-budget',type=int,help='Override the total observed token budget, including previous attempts')
    p=sub.add_parser('investigate',help='Run one focused evidence investigation with at most two tools')
    p.add_argument('workspace')
    p.add_argument('output')
    p.add_argument('--question',required=True)
    p.add_argument('--block',action='append',required=True,help='Whole source block to include, repeat up to sixteen times')
    p.add_argument('--billing-confirmation',help='Required for Codex and Claude Code subscriptions')
    p.add_argument('--literature-cutoff',required=True)
    add_model_arguments(p)
    p=sub.add_parser('confirm-billing',help='Record that this Claude subscription cannot buy paid extra usage')
    p.add_argument('output')
    p.add_argument('--provider',choices=('claude-code',),required=True)
    p.add_argument('--extra-usage-disabled',action='store_true',required=True,
                   help='Confirm that extra usage is turned off in Claude settings. Valid for 24 hours.')
    p=sub.add_parser('recommend',help='Add an OpenRouter editorial recommendation to a completed ensemble and write both reports')
    p.add_argument('run',help='Output folder of a completed OpenRouter ensemble')
    p.add_argument('--model',help='OpenRouter model for an unsaved recommendation. Defaults to the synthesis model')
    p.add_argument('--workspace',help='Reviewed workspace. Found from the run when omitted')
    p=sub.add_parser('report',help='Write REVIEW.md and REVIEW.txt from a review run, without model calls')
    p.add_argument('run',help='Output folder of a review run')
    p.add_argument('--workspace',help='Reviewed workspace. Found from the run when omitted')
    p.add_argument('--output-dir',help='Folder for the two reports. Defaults to the run folder')
    p=sub.add_parser('checks',help='Record offline prose and readability checks for a workspace')
    p.add_argument('workspace')
    p.add_argument('--scaffold-root',required=True)
    p.add_argument('--output',required=True)
    return sub


def build_parser(prog='peerreviewagents.engine'):
    parser=argparse.ArgumentParser(prog=prog,
        description='Build and inspect a local annotated manuscript workspace')
    add_subcommands(parser.add_subparsers(dest='command',required=True))
    return parser


def dispatch(parser,args):
    """Run one parsed engine command. The parser is used only for argument errors."""
    if args.command in ('review','investigate'):
        resolve_model(parser,args)
    if args.command=='investigate':
        from .focused_investigation import investigate
        memo=investigate(args.workspace,args.output,args.billing_confirmation,args.literature_cutoff,
                         args.question,args.block,model=args.model)
        print({'ready_for_adjudication':memo['ready_for_adjudication'],'output':str(Path(args.output)/'memo.json')})
    elif args.command=='import':
        from .ingest import import_paper
        paper=import_paper(args.pdf,args.output,args.xml,args.title,args.source_url,args.supplements)
        print(paper['title'])
        print(paper['statistics'])
    elif args.command=='add-review':
        from .annotations import save_review
        print(save_review(args.workspace,read(args.response),args.id)['annotation_counts'])
    elif args.command=='review':
        import datetime
        datetime.date.fromisoformat(args.literature_cutoff)
        from .reviewer import review
        if args.mode!='ensemble' and (args.reviewers!=2 or args.token_budget!=750000 or args.specialist_panel or args.synthesis_model is not None):
            parser.error('--reviewers, --specialist-panel, --synthesis-model and --token-budget apply only to ensemble mode')
        result=review(args.workspace,args.output,args.billing_confirmation,args.literature_cutoff,args.mode,args.scaffold_root,
                     domain_support=not args.legacy_tools,evidence_mode=args.evidence_mode,source_packet=args.source_packet,
                     historical_snapshots=args.historical_snapshots,model=args.model,reviewers=args.reviewers,
                     token_budget=args.token_budget,shared_images=args.source_image,
                     specialist_panel=args.specialist_panel,synthesis_model=args.synthesis_model)
        if args.mode=='ensemble' and provider_for(args.model)==OPENROUTER and result.get('status')=='complete':
            from .run_report import write_reports
            paths=write_reports(args.output,args.workspace)
            result={**result,'reports':{kind:str(path) for kind,path in paths.items()}}
        print(result)
    elif args.command=='resume':
        from .model_runtime import StudyBlocked
        from .resume import resume_ensemble
        try:
            result = resume_ensemble(args.run, workspace=args.workspace, synthesis_model=args.synthesis_model,
                synthesis_policy=args.synthesis_policy, max_output_tokens=args.synthesis_max_output_tokens,
                token_budget=args.token_budget)
        except (OSError, StudyBlocked, ValueError) as error:
            parser.exit(1, f'Resume stopped: {error}\n')
        print(result)
    elif args.command=='confirm-billing':
        from .billing import claude_billing_record
        from .model_runtime import auth_status
        from .storage import write
        record=claude_billing_record(auth_status(args.provider))
        write(args.output,record)
        print({'output':args.output,'subscription_type':record['subscription_type'],'valid_hours':24})
    elif args.command=='recommend':
        from .editorial import recommend
        from .model_runtime import StudyBlocked
        try:
            print(recommend(args.run, model=args.model, workspace=args.workspace))
        except (OSError, StudyBlocked, ValueError) as error:
            parser.exit(1, f'Editorial recommendation stopped: {error}\n')
    elif args.command=='report':
        from .run_report import write_reports
        paths=write_reports(args.run,args.workspace,args.output_dir)
        print({kind:str(path) for kind,path in paths.items()})
    elif args.command=='checks':
        from .scaffold_checks import build_report,compact_summary
        from .storage import write
        report=build_report(args.workspace,args.scaffold_root)
        write(args.output,report)
        print(compact_summary(report))
    elif args.command=='result-map':
        from .annotations import verify_workspace
        from .result_map import build_result_map
        from .storage import write
        result = build_result_map(verify_workspace(args.workspace))
        write(args.output,result)
        print(result['coverage'])
    else:
        from .annotations import verify_workspace
        print('Verified manuscript '+verify_workspace(args.workspace)['id'])


def main(argv=None):
    parser=build_parser()
    dispatch(parser,parser.parse_args(argv))


if __name__=='__main__':
    main()
