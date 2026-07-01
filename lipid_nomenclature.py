"""
Canonical lipid nomenclature corrections for the ACS stratification pipeline.

Usage in any notebook:
    from lipid_nomenclature import CANONICAL_RENAME, canonicalize

    # Apply to a pandas Series of feature names (after digit-stripping):
    df['feature'] = df['feature'].replace(CANONICAL_RENAME)

    # Apply to a single name:
    label = canonicalize('219OxPE (766)')   # -> 'PE(P-16:0/14-HDPA-n3)'
"""

import re

# Master rename map: canonical (digit-stripped) name -> corrected display name.
# All keys are post-digit-strip forms (e.g. 'OxPE (766)', not '219OxPE (766)').
CANONICAL_RENAME: dict[str, str] = {
    # ------------------------------------------------------------------
    # Ceramides: Cer-NS / Cer-NDS  ->  IUPAC ;O2 backbone notation
    # ------------------------------------------------------------------
    'Cer-NS d18:2/24:0':         'Cer 18:2;O2/24:0',
    'Cer-NDS d18:0/22:1':        'Cer 18:0;O2/22:1',
    'Cer-NS d17:1/22:0':         'Cer 17:1;O2/22:0',
    'Cer-NS d18:1/23:0':         'Cer 18:1;O2/23:0',
    'Cer-NS d17:1/20:0':         'Cer 17:1;O2/20:0',
    'Cer-NS d18:2/20:0':         'Cer 18:2;O2/20:0',
    'Cer-NDS d18:0/18:0':        'Cer 18:0;O2/18:0',
    'Cer-NS d18:1/20:0':         'Cer 18:1;O2/20:0',
    'Cer-NS d18:1/18:0':         'Cer 18:1;O2/18:0',
    'Cer-NS d17:1/22:1':         'Cer 17:1;O2/22:1',
    'Cer-NS d17:1/23:1':         'Cer d17:1/23:1',

    # ------------------------------------------------------------------
    # PC / SM
    # ------------------------------------------------------------------
    'PC 40:2':                   'PC 22:1-18:1',
    'PC 32:1e':                  'PC 14:0-18:1',
    'PC 18:0e/16:0':             'PC O-18:0/16:0',
    'PC 18:0e/20:4':             'PC O-18:0/20:4',
    'PC 18:0':                   'PC 10:0-8:0',
    'PC 13:0-13:0':              'PC 10:0-16:0',
    'SM d30:1':                  'SM 16:1;O2/14:0',

    # ------------------------------------------------------------------
    # Oxidised phospholipids  ->  structural / unambiguous names
    # ------------------------------------------------------------------
    'OxPG 18:0-18:0+1O(1Cyc)':  'UK643',
    'OxPC 16:0-20:4+1O':         'PC 16:0/12-HETE',
    'OxPC 18:1-20:4+1O':         'PC 18:1/12-HETE',
    'OxPC 18:0-20:4+1O':         'PC 18:0/12-HETE',
    'OxPE (766)':                'PE(P-16:0/14-HDPA-n3)',
    'OxPE (764)':                'PE(P 16:O/14-HAdA)',
    'OxPE (780)':                'PE 16:0/14-HDPA-n3',
    'OxPE 18:0-20:3+1O(1Cyc)':  'PE 18:0/12-HETE',
    'OxPC 38:4+1O':              'OxPC (16:0/14-HAdA)',
    'OxPE(P-16:0/14-HAdA)':     'PE(P-16:0/14-HAdA)',
    'OxPC 38:5+1O':              'PC 16:0/14-HDPA-n3',
    'OxPI (901)':                'PI(18:0/12-HETE)',
    'OxPI (899)':                'PI(18:1/12-HETE)',
    'OxPS (826)':                'UK826',

    # ------------------------------------------------------------------
    # HODE isomer  (leading dash stripped by digit-strip routine)
    # ------------------------------------------------------------------
    '-HODE':                     '13-HODE',

    # ------------------------------------------------------------------
    # PE re-annotated as structurally unresolved
    # ------------------------------------------------------------------
    'PE 16:0/14-HDOHE1':         'UK99324',

    # ------------------------------------------------------------------
    # UK resolved to structural identity
    # ------------------------------------------------------------------
    'UK1197':                    'PC 16:0-8:0',
}


def canonicalize(name: str) -> str:
    """Strip leading digits then apply CANONICAL_RENAME.

    Examples
    --------
    canonicalize('219OxPE (766)')  -> 'PE(P-16:0/14-HDPA-n3)'
    canonicalize('UK1197')         -> 'PC 16:0-8:0'
    canonicalize('UK999')          -> 'UK999'   (no match; returned unchanged)
    """
    stripped = re.sub(r'^\d+', '', str(name)).strip()
    return CANONICAL_RENAME.get(stripped, stripped)
