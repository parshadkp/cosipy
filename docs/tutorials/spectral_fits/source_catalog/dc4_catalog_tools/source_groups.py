"""Table 7 of the DC4 paper, excluding the 18 prompt burst/GRB/MGF entries.

Values identify entries in the previous component catalog. Ordering follows the
paper. Background components remain separate from the astrophysical catalog.
"""

SOURCE_GROUPS = {
    'positrons_disk': ('positrons_26al_line', 'positrons_26al_cont',
                       'positrons_44ti_line', 'positrons_44ti_cont'),
    'positrons_thin_disk': ('positrons_thin_disk_line', 'positrons_thin_disk_cont'),
    'narrow_bulge_511': ('narrow_bulge_511',),
    'broad_bulge_511': ('broad_bulge_511',),
    'positrons_central_source': ('positrons_central_source',),
    'positron_annihilation_in_flight': ('positron_annihilation_in_flight',),
    'lmc_511': ('lmc_511',),
    'm31_511': ('m31_511',),
    'virgo_511': ('virgo_511',),
    'tuc_47': ('tuc_47',),
    'omega_cen': ('omega_cen',),
    'ngc_6397': ('ngc_6397',),
    'ngc_6121': ('ngc_6121',),
    'vela_snr_511': ('vela_snr_511',),
    'co_nova': ('co_nova_continuum', 'co_nova_511kev', 'co_nova_478kev'),
    'al26_ne2001': ('al26_ne2001',),
    'fe60_ne2001': ('fe60_ne2001',),
    'cygnus_region': ('al26_cyg_region', 'fe60_cyg_region'),
    'casa_g16_distribution': ('casa_g16_distribution',),
    'g1903': ('g1903',),
    'kepler': ('kepler',),
    'orion_eridanus': ('orion_eridanus',),
    'upper_scorpius': ('upper_scorpius',),
    'sn1987a': ('sn1987a',),
    'tycho': ('tycho',),
    'vela_jr_44ti': ('vela_jr_44ti',),
    'crab': ('crab',),
    'psr_j1846': ('psr_j1846',),
    'cyg_x1_hard': ('cyg_x1_hard',),
    'cyg_x3': ('cyg_x3',),
    'maxi_j1820': ('maxi_j1820',),
    'maxi_j1348': ('maxi_j1348',),
    'one_e_1740_compow': ('one_e_1740_compow',),
    'grs_1758_258': ('grs_1758_258',),
    'psr_b1259': ('psr_b1259',),
    'ls_5039': ('ls_5039',),
    'one_rxs_j170849': ('one_rxs_j170849',),
    'generic_magnetar': ('generic_magnetar',),
    'cena': ('cena',),
    'ngc1068': ('ngc1068',),
    'ngc4151': ('ngc4151',),
    'four_c_71p07': ('four_c_71p07',),
    'four_c_21p35': ('four_c_21p35',),
    'three_c_454p3': ('three_c_454p3',),
}

SOURCE_LABELS = dict(zip(SOURCE_GROUPS, (
    'Disk (positrons)', 'Thin Disk (positrons)', 'Narrow Bulge', 'Broad Bulge',
    'Central Source', 'In-flight annihilation', 'LMC', 'M31', 'Virgo',
    '47 Tuc', 'Omega Centauri', 'NGC 6397', 'NGC 6121', 'Vela', 'Nova CO',
    'Galactic 26Al', 'Galactic 60Fe', 'Cygnus region', 'Cassiopeia A',
    'G1.9+0.3', 'Kepler', 'Orion-Eridanus', 'Upper Scorpius', 'SN 1987A',
    'Tycho', 'Vela Jr.', 'Crab', 'PSR J1846-0258', 'Cygnus X-1', 'Cygnus X-3',
    'MAXI J1820+070', 'MAXI J1348-630', '1E 1740.7-2942', 'GRS 1758-258',
    'PSR B1259-63', 'LS 5039', '1RXS J170849', 'Generic magnetar',
    'Centaurus A', 'NGC 1068', 'NGC 4151', '4C+71.07', '4C+21.35', '3C 454.3',
)))

COMPONENT_TO_SOURCE = {member: name for name, members in SOURCE_GROUPS.items()
                       for member in members}
assert len(SOURCE_GROUPS) == 62 - 18 == 44
assert sum(map(len, SOURCE_GROUPS.values())) == len(COMPONENT_TO_SOURCE) == 51
