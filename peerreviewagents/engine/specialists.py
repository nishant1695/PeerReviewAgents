"""Scope and ordering of the five evidence-linked specialist reviewers."""

SPECIALISTS = {
    'scientific_validity': (
        'Scientific Validity',
        'Trace the central claims to the actual design and results. Check controls, comparators, '
        'confounding, alternative explanations, replication, and whether conclusions extend beyond '
        'the tested population or conditions.',
    ),
    'data_analysis': (
        'Quantitative Evidence',
        'Trace consequential numbers to their definitions, denominators, units of analysis, and '
        'reported methods. Check statistical assumptions, uncertainty, exclusions, evaluation splits, '
        'data leakage, and whether numerical claims agree across text, tables, and figures.',
    ),
    'contribution_context': (
        'Contribution and Prior Work',
        'Identify the claimed advance and assess it against the closest relevant prior work. '
        'Use focused literature or citation checks when useful and available. Distinguish verified '
        'attribution, a gap in the search, and what the manuscript actually adds.',
    ),
    'reporting_reproducibility': (
        'Reporting and Reproducibility',
        'Trace central results through the described inputs, methods, software, and outputs. '
        'Check whether materials, data, code, and critical parameters are described and accessible. '
        'Prioritize omissions or ambiguity that impede interpretation or reproduction.',
    ),
    'ethics': (
        'Ethics',
        'Assess applicable approvals, consent, trial registration, privacy and data governance, '
        'safety disclosures, funding, and competing interests. Treat missing or ambiguous disclosures '
        'as questions for the authors and distinguish them from documented contradictions.',
    ),
}


def reviewer_roles(protocol):
    """Read the saved panel in slot order. Older runs used general reviewers."""
    count = protocol['reviewers']
    roles = protocol.get('reviewer_roles')
    if roles is None:
        return [None] * count
    if roles != list(SPECIALISTS) or len(roles) != count:
        raise ValueError('Saved specialist panel does not match the five reviewer slots')
    return roles
