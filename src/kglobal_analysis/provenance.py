"""Source definitions for explicitly identified CPU/Fortran producers.

Exact revisions only: neither a run's file names nor its simulation revision
identify the separate reducer executable used to create a spectrum.
"""

_CURRENT = '5362eaf54d7b7c71792ca6aa96673b8e334e7bd3'
# Reducer change and audited releases (including 1.4.3).
_ENERGY = {
    'ad7e8ecbae2d52d2928ca1352c0d608b7528900b': 'guiding_center_kinetic_without_exb_drift',
    '127f955bd9773bca96e4bce7904d120d86c86b44': 'guiding_center_kinetic_plus_exb_drift',
    '9c6eb2566d9c8aedd127a3c5f9cf06fc2bc6e1fd': 'guiding_center_kinetic_plus_exb_drift',
    _CURRENT: 'guiding_center_kinetic_plus_exb_drift',
}
_EPAR = {
    '7c7942ae0f419e1f3fb5cabb9ccc634b7331372d': 'eparmovie_with_hyperviscosity',
    '07b0b2537f26626b0be5bd586210049a4932e469': 'epar',
    '958becfa7c399dc918140cb9b013a15a5703cae9': 'epar',
    _CURRENT: 'epar',
}


def energy_definition(reducer_revision: str | None) -> str:
    """Describe the KGlobal branch of an explicitly identified reducer."""
    return _ENERGY.get(reducer_revision, 'unknown')


def epar_attrs(storage_name: str, writer_revision: str | None) -> dict[str, str]:
    if storage_name != 'epar':
        return {}
    attrs = {'epar_definition': _EPAR.get(writer_revision, 'unknown')}
    if writer_revision is not None:
        attrs.update(writer_revision=writer_revision, writer_revision_evidence='caller supplied')
    return attrs
