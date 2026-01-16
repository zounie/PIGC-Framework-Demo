# -*- coding: utf-8 -*-
"""
PIGC Framework Parameter Calculation - Demo Script
==================================================
This script demonstrates the Physics-Informed Geological Characterization (PIGC)
framework for calculating tunnel settlement prediction features.

It processes geological and geometric data to output:
1. Equivalent Stiffness (Eur) for Overburden (Eur,a) and Face (Eur,f).
2. Heterogeneity Index (HI_f) and Mixed-Face Condition Ratio (MFC_f).
3. Geometric factors (C, W) and modified Poisson's ratio (mu_a).

The calculation logic strictly adheres to the stress accumulation method
detailed in the associated research manuscript.

Author: Zou Nie
Date: 2026-01-16
"""

import pandas as pd
import numpy as np
import warnings
import itertools
import io

warnings.filterwarnings('ignore')


# ==========================================
# 1. Data Loading (Embedded Dataset)
# ==========================================

def get_demo_data():
    """
    Returns the embedded dataset (Hefei Metro Line 7 - 50 Rings Snippet).
    """
    # Soil Parameter Data
    # Columns: [Layer Name, Soil Type, Rho, c, phi, Es1-2, E0, E_rock, K0, mu, m_t, m]
    params_data = [
        ['<1-1>', 'A', 1.80, 5.00, 12.00, 3.00, None, None, 0.65, 0.39, 7.50, 0.80],  # Artificial Fill
        ['<1-2>', 'A', 1.80, 18.00, 8.00, 4.00, None, None, 0.55, 0.35, 6.00, 0.80],  # Plain Fill
        ['<3-1-1>', 'A', 1.91, 35.00, 15.00, 7.00, None, None, 0.47, 0.32, 5.00, 0.75],  # Clay
        ['<3-1-2>', 'A', 1.94, 50.00, 15.00, 12.15, None, None, 0.40, 0.29, 4.00, 0.70],  # Hard Clay
        ['<3-2-1>', 'A', 1.96, 24.45, 15.30, 5.00, None, None, 0.47, 0.32, 5.00, 0.75],  # Silty Clay
        ['<3-2-2>', 'A', 1.97, 38.98, 17.69, 8.93, None, None, 0.41, 0.29, 4.50, 0.75],  # Hard Silty Clay
        ['<6-1>', 'A', 1.92, 37.00, 21.00, 12.50, None, None, 0.40, 0.29, 4.00, 0.70],  # Muddy Sandstone
        ['<6-2>', 'B', 2.10, 50.00, 25.00, None, 45.00, None, 0.28, 0.22, 2.50, 0.50],  # Strong Weathered Rock
        ['<6-3>', 'C', 2.25, 100.00, 28.00, None, None, 5.00, 0.27, 0.21, None, None]  # Mod. Weathered Rock
    ]
    cols = ['LayerName', 'LayerType', 'Rho', 'c', 'phi', 'Es1_2', 'E0', 'E_rock', 'K0', 'mu', 'm_t', 'm']
    df_params = pd.DataFrame(params_data, columns=cols)

    # Thickness and Geometry Data (50 Rings)
    thickness_data = [
        {'RingID': 1, 'z': 8.9074672, 'GroundLevel': 21.94086537, 'WaterLevel': 18.81182768, '<1-1>': 1.459542913,
         '<1-2>': 1.835476569, '<3-1-1>': 0.009504227, '<3-1-2>': 0, '<3-2-1>': 6.92177054, '<3-2-2>': 13.31503603,
         '<6-1>': 3.170459723, '<6-2>': 3.495493232, '<6-3>': 12.868554},
        {'RingID': 2, 'z': 8.8978534, 'GroundLevel': 21.95705844, 'WaterLevel': 18.82148987, '<1-1>': 1.46021725,
         '<1-2>': 1.835495519, '<3-1-1>': 0.010302517, '<3-1-2>': 0, '<3-2-1>': 6.859922815, '<3-2-2>': 13.37603562,
         '<6-1>': 3.164470247, '<6-2>': 3.524654471, '<6-3>': 12.86845376},
        {'RingID': 3, 'z': 8.8863618, 'GroundLevel': 21.9732501, 'WaterLevel': 18.8311513, '<1-1>': 1.460879826,
         '<1-2>': 1.83551422, '<3-1-1>': 0.011110771, '<3-1-2>': 0, '<3-2-1>': 6.797673442, '<3-2-2>': 13.43765442,
         '<6-1>': 3.158460829, '<6-2>': 3.553833237, '<6-3>': 12.86835482},
        {'RingID': 4, 'z': 8.8751398, 'GroundLevel': 21.9894339, 'WaterLevel': 18.840807, '<1-1>': 1.461529894,
         '<1-2>': 1.835532591, '<3-1-1>': 0.011929232, '<3-1-2>': 0, '<3-2-1>': 6.735015929, '<3-2-2>': 13.49990486,
         '<6-1>': 3.152432463, '<6-2>': 3.583021355, '<6-3>': 12.86825764},
        {'RingID': 5, 'z': 8.8633078, 'GroundLevel': 22.005602, 'WaterLevel': 18.85045147, '<1-1>': 1.462166759,
         '<1-2>': 1.835550524, '<3-1-1>': 0.012757959, '<3-1-2>': 0, '<3-2-1>': 6.67195068, '<3-2-2>': 13.56278625,
         '<6-1>': 3.146386702, '<6-2>': 3.612207294, '<6-3>': 12.86816277},
        {'RingID': 6, 'z': 8.8498214, 'GroundLevel': 22.02174588, 'WaterLevel': 18.8600797, '<1-1>': 1.462789747,
         '<1-2>': 1.835567923, '<3-1-1>': 0.013596884, '<3-1-2>': 0, '<3-2-1>': 6.60848134, '<3-2-2>': 13.62628742,
         '<6-1>': 3.140325279, '<6-2>': 3.641376542, '<6-3>': 12.86807073},
        {'RingID': 7, 'z': 8.8363832, 'GroundLevel': 22.03785649, 'WaterLevel': 18.86968789, '<1-1>': 1.463398091,
         '<1-2>': 1.835584821, '<3-1-1>': 0.014445847, '<3-1-2>': 0, '<3-2-1>': 6.544612584, '<3-2-2>': 13.69038825,
         '<6-1>': 3.13424989, '<6-2>': 3.670510486, '<6-3>': 12.86798134},
        {'RingID': 8, 'z': 8.822336, 'GroundLevel': 22.05392426, 'WaterLevel': 18.87927329, '<1-1>': 1.463990922,
         '<1-2>': 1.835601286, '<3-1-1>': 0.01530462, '<3-1-2>': 0, '<3-2-1>': 6.480350186, '<3-2-2>': 13.75506225,
         '<6-1>': 3.128162202, '<6-2>': 3.699586771, '<6-3>': 12.86789424},
        {'RingID': 9, 'z': 8.8076802, 'GroundLevel': 22.06993976, 'WaterLevel': 18.88883454, '<1-1>': 1.464567298,
         '<1-2>': 1.835617383, '<3-1-1>': 0.016172941, '<3-1-2>': 0, '<3-2-1>': 6.41569912, '<3-2-2>': 13.82027978,
         '<6-1>': 3.122063656, '<6-2>': 3.728580602, '<6-3>': 12.86780908},
        {'RingID': 10, 'z': 8.7912052, 'GroundLevel': 22.0858939, 'WaterLevel': 18.89837142, '<1-1>': 1.465126247,
         '<1-2>': 1.835633178, '<3-1-1>': 0.017050527, '<3-1-2>': 0, '<3-2-1>': 6.350663668, '<3-2-2>': 13.88601076,
         '<6-1>': 3.115955478, '<6-2>': 3.757465794, '<6-3>': 12.86772552},
        {'RingID': 11, 'z': 8.7749458, 'GroundLevel': 22.10177867, 'WaterLevel': 18.9078852, '<1-1>': 1.465666799,
         '<1-2>': 1.835648742, '<3-1-1>': 0.0179371, '<3-1-2>': 0, '<3-2-1>': 6.28524548, '<3-2-2>': 13.95222509,
         '<6-1>': 3.109838458, '<6-2>': 3.786216173, '<6-3>': 12.86764318},
        {'RingID': 12, 'z': 8.758079, 'GroundLevel': 22.11758721, 'WaterLevel': 18.91737849, '<1-1>': 1.466188021,
         '<1-2>': 1.835664154, '<3-1-1>': 0.018832391, '<3-1-2>': 0, '<3-2-1>': 6.219444472, '<3-2-2>': 14.01889458,
         '<6-1>': 3.103713009, '<6-2>': 3.814806214, '<6-3>': 12.86756166},
        {'RingID': 13, 'z': 8.7401164, 'GroundLevel': 22.13331389, 'WaterLevel': 18.92685508, '<1-1>': 1.466689053,
         '<1-2>': 1.8356795, '<3-1-1>': 0.019736124, '<3-1-2>': 0, '<3-2-1>': 6.153260311, '<3-2-2>': 14.08599315,
         '<6-1>': 3.097579247, '<6-2>': 3.843211565, '<6-3>': 12.86748047},
        {'RingID': 14, 'z': 8.7211848, 'GroundLevel': 22.14895553, 'WaterLevel': 18.93632052, '<1-1>': 1.46716921,
         '<1-2>': 1.835694886, '<3-1-1>': 0.020648032, '<3-1-2>': 0, '<3-2-1>': 6.08669126, '<3-2-2>': 14.15349881,
         '<6-1>': 3.09143673, '<6-2>': 3.871411226, '<6-3>': 12.86739908},
        {'RingID': 15, 'z': 8.7021314, 'GroundLevel': 22.16451243, 'WaterLevel': 18.94578269, '<1-1>': 1.467628119,
         '<1-2>': 1.835710438, '<3-1-1>': 0.021567834, '<3-1-2>': 0, '<3-2-1>': 6.019735214, '<3-2-2>': 14.22139277,
         '<6-1>': 3.085284336, '<6-2>': 3.899389675, '<6-3>': 12.86731681},
        {'RingID': 16, 'z': 8.6824722, 'GroundLevel': 22.17999114, 'WaterLevel': 18.95525307, '<1-1>': 1.468065959,
         '<1-2>': 1.835726313, '<3-1-1>': 0.022495267, '<3-1-2>': 0, '<3-2-1>': 5.952387617, '<3-2-2>': 14.28965924,
         '<6-1>': 3.079119691, '<6-2>': 3.927142066, '<6-3>': 12.86723283},
        {'RingID': 17, 'z': 8.6609744, 'GroundLevel': 22.19540749, 'WaterLevel': 18.96474827, '<1-1>': 1.468483637,
         '<1-2>': 1.835742715, '<3-1-1>': 0.023430191, '<3-1-2>': 0, '<3-2-1>': 5.8846377, '<3-2-2>': 14.35829758,
         '<6-1>': 3.07293847, '<6-2>': 3.954680232, '<6-3>': 12.86714606},
        {'RingID': 18, 'z': 8.639718, 'GroundLevel': 22.21079132, 'WaterLevel': 18.97429256, '<1-1>': 1.468882526,
         '<1-2>': 1.835759903, '<3-1-1>': 0.024373192, '<3-1-2>': 0, '<3-2-1>': 5.816444838, '<3-2-2>': 14.42736604,
         '<6-1>': 3.066732375, '<6-2>': 3.982042373, '<6-3>': 12.86705513},
        {'RingID': 19, 'z': 8.6178572, 'GroundLevel': 22.2261937, 'WaterLevel': 18.98392184, '<1-1>': 1.469262291,
         '<1-2>': 1.835778156, '<3-1-1>': 0.025328036, '<3-1-2>': 0, '<3-2-1>': 5.747638364, '<3-2-2>': 14.49714318,
         '<6-1>': 3.06048282, '<6-2>': 4.009310756, '<6-3>': 12.86695857},
        {'RingID': 20, 'z': 8.5943762, 'GroundLevel': 22.24168211, 'WaterLevel': 18.99367935, '<1-1>': 1.469612479,
         '<1-2>': 1.835797458, '<3-1-1>': 0.02630864, '<3-1-2>': 0, '<3-2-1>': 5.677641389, '<3-2-2>': 14.568566,
         '<6-1>': 3.054148127, '<6-2>': 4.036620009, '<6-3>': 12.86685646},
        {'RingID': 21, 'z': 8.5709214, 'GroundLevel': 22.25728068, 'WaterLevel': 19.00356156, '<1-1>': 1.469899371,
         '<1-2>': 1.83581628, '<3-1-1>': 0.02734739, '<3-1-2>': 0, '<3-2-1>': 5.605182159, '<3-2-2>': 14.64372778,
         '<6-1>': 3.04766227, '<6-2>': 4.064109157, '<6-3>': 12.86675689},
        {'RingID': 22, 'z': 8.546864, 'GroundLevel': 22.26980679, 'WaterLevel': 19.01284944, '<1-1>': 1.469437581,
         '<1-2>': 1.835824891, '<3-1-1>': 0.028718214, '<3-1-2>': 0, '<3-2-1>': 5.517844032, '<3-2-2>': 14.73647795,
         '<6-1>': 3.040849722, '<6-2>': 4.084583389, '<6-3>': 12.86671134},
        {'RingID': 23, 'z': 8.5222044, 'GroundLevel': 22.28145699, 'WaterLevel': 19.021988, '<1-1>': 1.468786302,
         '<1-2>': 1.835830394, '<3-1-1>': 0.030173783, '<3-1-2>': 0, '<3-2-1>': 5.426722511, '<3-2-2>': 14.83361612,
         '<6-1>': 3.033971758, '<6-2>': 4.102990803, '<6-3>': 12.86668222},
        {'RingID': 24, 'z': 8.4957546, 'GroundLevel': 22.29216077, 'WaterLevel': 19.03096611, '<1-1>': 1.467944172,
         '<1-2>': 1.835832886, '<3-1-1>': 0.031714342, '<3-1-2>': 0, '<3-2-1>': 5.331813598, '<3-2-2>': 14.93499807,
         '<6-1>': 3.027041328, '<6-2>': 4.119152516, '<6-3>': 12.86666904},
        {'RingID': 25, 'z': 8.4695056, 'GroundLevel': 22.30185435, 'WaterLevel': 19.03979487, '<1-1>': 1.466909445,
         '<1-2>': 1.835833311, '<3-1-1>': 0.033341838, '<3-1-2>': 0, '<3-2-1>': 5.233011363, '<3-2-2>': 15.04045102,
         '<6-1>': 3.020064119, '<6-2>': 4.13286916, '<6-3>': 12.86666679},
        {'RingID': 26, 'z': 8.4426564, 'GroundLevel': 22.31048119, 'WaterLevel': 19.04849851, '<1-1>': 1.465680943,
         '<1-2>': 1.835833311, '<3-1-1>': 0.03505842, '<3-1-2>': 0, '<3-2-1>': 5.130198504, '<3-2-2>': 15.14973246,
         '<6-1>': 3.01304332, '<6-2>': 4.1439365, '<6-3>': 12.86666679},
        {'RingID': 27, 'z': 8.4152076, 'GroundLevel': 22.31799129, 'WaterLevel': 19.05710611, '<1-1>': 1.464259078,
         '<1-2>': 1.835833311, '<3-1-1>': 0.036866716, '<3-1-2>': 0, '<3-2-1>': 5.023244288, '<3-2-2>': 15.26259366,
         '<6-1>': 3.005980916, '<6-2>': 4.152159616, '<6-3>': 12.86666679},
        {'RingID': 28, 'z': 8.3857968, 'GroundLevel': 22.32434834, 'WaterLevel': 19.0656483, '<1-1>': 1.4626472,
         '<1-2>': 1.835833295, '<3-1-1>': 0.038768589, '<3-1-2>': 0, '<3-2-1>': 4.912058154, '<3-2-2>': 15.37875528,
         '<6-1>': 2.998879273, '<6-2>': 4.157378094, '<6-3>': 12.86667124},
        {'RingID': 29, 'z': 8.3567638, 'GroundLevel': 22.32952394, 'WaterLevel': 19.07415456, '<1-1>': 1.46085025,
         '<1-2>': 1.83583319, '<3-1-1>': 0.040767408, '<3-1-2>': 0, '<3-2-1>': 4.796545867, '<3-2-2>': 15.49796325,
         '<6-1>': 2.991738843, '<6-2>': 4.159453618, '<6-3>': 12.86670006},
        {'RingID': 30, 'z': 8.3271332, 'GroundLevel': 22.33350172, 'WaterLevel': 19.08264744, '<1-1>': 1.458872999,
         '<1-2>': 1.835832911, '<3-1-1>': 0.042869821, '<3-1-2>': 0, '<3-2-1>': 4.676665577, '<3-2-2>': 15.61997597,
         '<6-1>': 2.984555531, '<6-2>': 4.15828043, '<6-3>': 12.86677659},
        {'RingID': 31, 'z': 8.2957532, 'GroundLevel': 22.3362771, 'WaterLevel': 19.09113015, '<1-1>': 1.456720307,
         '<1-2>': 1.835832392, '<3-1-1>': 0.045083576, '<3-1-2>': 0, '<3-2-1>': 4.552549384, '<3-2-2>': 15.74453006,
         '<6-1>': 2.977326503, '<6-2>': 4.15380429, '<6-3>': 12.86691868},
        {'RingID': 32, 'z': 8.2645426, 'GroundLevel': 22.33786384, 'WaterLevel': 19.09957978, '<1-1>': 1.454395652,
         '<1-2>': 1.835831626, '<3-1-1>': 0.047419056, '<3-1-2>': 0, '<3-2-1>': 4.424581568, '<3-2-2>': 15.8713092,
         '<6-1>': 2.970047926, '<6-2>': 4.146040236, '<6-3>': 12.86712859},
        {'RingID': 33, 'z': 8.2327366, 'GroundLevel': 22.33830356, 'WaterLevel': 19.10795586, '<1-1>': 1.451903522,
         '<1-2>': 1.835830649, '<3-1-1>': 0.049886915, '<3-1-2>': 0, '<3-2-1>': 4.293378045, '<3-2-2>': 15.99991688,
         '<6-1>': 2.962715818, '<6-2>': 4.135091889, '<6-3>': 12.86739661},
        {'RingID': 34, 'z': 8.200336, 'GroundLevel': 22.33765864, 'WaterLevel': 19.11619539, '<1-1>': 1.449247141,
         '<1-2>': 1.835829518, '<3-1-1>': 0.052501316, '<3-1-2>': 0, '<3-2-1>': 4.159780025, '<3-2-2>': 16.12989293,
         '<6-1>': 2.955323111, '<6-2>': 4.121134509, '<6-3>': 12.86770662},
        {'RingID': 35, 'z': 8.1660098, 'GroundLevel': 22.33601223, 'WaterLevel': 19.12421764, '<1-1>': 1.446428822,
         '<1-2>': 1.835828301, '<3-1-1>': 0.055280733, '<3-1-2>': 0, '<3-2-1>': 4.024803912, '<3-2-2>': 16.26074009,
         '<6-1>': 2.947857858, '<6-2>': 4.104410249, '<6-3>': 12.86804002},
        {'RingID': 36, 'z': 8.1318528, 'GroundLevel': 22.33345723, 'WaterLevel': 19.13193201, '<1-1>': 1.443452425,
         '<1-2>': 1.835827066, '<3-1-1>': 0.058243048, '<3-1-2>': 0, '<3-2-1>': 3.889577416, '<3-2-2>': 16.3919519,
         '<6-1>': 2.940310807, '<6-2>': 4.085203873, '<6-3>': 12.86837853},
        {'RingID': 37, 'z': 8.0970366, 'GroundLevel': 22.3300963, 'WaterLevel': 19.13924417, '<1-1>': 1.440324108,
         '<1-2>': 1.835825872, '<3-1-1>': 0.061405815, '<3-1-2>': 0, '<3-2-1>': 3.755281695, '<3-2-2>': 16.52300197,
         '<6-1>': 2.932674196, '<6-2>': 4.063837746, '<6-3>': 12.86870598},
        {'RingID': 38, 'z': 8.0622202, 'GroundLevel': 22.32604845, 'WaterLevel': 19.14606863, '<1-1>': 1.437054879,
         '<1-2>': 1.835824765, '<3-1-1>': 0.064783112, '<3-1-2>': 0, '<3-2-1>': 3.623072032, '<3-2-2>': 16.6533399,
         '<6-1>': 2.924942909, '<6-2>': 4.040681946, '<6-3>': 12.86900932},
        {'RingID': 39, 'z': 8.0274038, 'GroundLevel': 22.32143646, 'WaterLevel': 19.15232642, '<1-1>': 1.43365811,
         '<1-2>': 1.835823781, '<3-1-1>': 0.068389233, '<3-1-2>': 0, '<3-2-1>': 3.494044407, '<3-2-2>': 16.78240699,
         '<6-1>': 2.917111455, '<6-2>': 4.016119341, '<6-3>': 12.86927906},
        {'RingID': 40, 'z': 7.9925874, 'GroundLevel': 22.3163845, 'WaterLevel': 19.15794739, '<1-1>': 1.430148773,
         '<1-2>': 1.835822941, '<3-1-1>': 0.072240121, '<3-1-2>': 0, '<3-2-1>': 3.369197903, '<3-2-2>': 16.90966639,
         '<6-1>': 2.909171746, '<6-2>': 3.990534817, '<6-3>': 12.86950931},
        {'RingID': 41, 'z': 7.957771, 'GroundLevel': 22.3110048, 'WaterLevel': 19.16287318, '<1-1>': 1.426543528,
         '<1-2>': 1.835822254, '<3-1-1>': 0.076348619, '<3-1-2>': 0, '<3-2-1>': 3.249414392, '<3-2-2>': 17.03463935,
         '<6-1>': 2.901120069, '<6-2>': 3.964282356, '<6-3>': 12.86969755},
        {'RingID': 42, 'z': 7.9229548, 'GroundLevel': 22.30539702, 'WaterLevel': 19.16705811, '<1-1>': 1.422859742,
         '<1-2>': 1.835821719, '<3-1-1>': 0.080725819, '<3-1-2>': 0, '<3-2-1>': 3.135437399, '<3-2-2>': 17.15688497,
         '<6-1>': 2.89295481, '<6-2>': 3.937679523, '<6-3>': 12.86984416},
        {'RingID': 43, 'z': 7.8881384, 'GroundLevel': 22.29965453, 'WaterLevel': 19.17047596, '<1-1>': 1.419115692,
         '<1-2>': 1.835821326, '<3-1-1>': 0.085378973, '<3-1-2>': 0, '<3-2-1>': 3.02781895, '<3-2-2>': 17.27599252,
         '<6-1>': 2.884675647, '<6-2>': 3.911018004, '<6-3>': 12.86995191},
        {'RingID': 44, 'z': 7.853322, 'GroundLevel': 22.29385567, 'WaterLevel': 19.17311207, '<1-1>': 1.415328256,
         '<1-2>': 1.835821058, '<3-1-1>': 0.090315781, '<3-1-2>': 0, '<3-2-1>': 2.926964635, '<3-2-2>': 17.39157686,
         '<6-1>': 2.876281352, '<6-2>': 3.884542079, '<6-3>': 12.87002544},
        {'RingID': 45, 'z': 7.8185056, 'GroundLevel': 22.28806598, 'WaterLevel': 19.17496046, '<1-1>': 1.411512116,
         '<1-2>': 1.835820893, '<3-1-1>': 0.095546391, '<3-1-2>': 0, '<3-2-1>': 2.833156884, '<3-2-2>': 17.50330057,
         '<6-1>': 2.867767605, '<6-2>': 3.858454112, '<6-3>': 12.87007072},
        {'RingID': 46, 'z': 7.7836892, 'GroundLevel': 22.28233241, 'WaterLevel': 19.17602213, '<1-1>': 1.407680204,
         '<1-2>': 1.835820806, '<3-1-1>': 0.101078371, '<3-1-2>': 0, '<3-2-1>': 2.746593927, '<3-2-2>': 17.61091339,
         '<6-1>': 2.859133855, '<6-2>': 3.832903661, '<6-3>': 12.8700946},
        {'RingID': 47, 'z': 7.748873, 'GroundLevel': 22.27668881, 'WaterLevel': 19.17630296, '<1-1>': 1.403843359,
         '<1-2>': 1.83582077, '<3-1-1>': 0.106918482, '<3-1-2>': 0, '<3-2-1>': 2.66741099, '<3-2-2>': 17.71422629,
         '<6-1>': 2.850380953, '<6-2>': 3.808001183, '<6-3>': 12.87010445},
        {'RingID': 48, 'z': 7.7140566, 'GroundLevel': 22.27116382, 'WaterLevel': 19.17581727, '<1-1>': 1.400010347,
         '<1-2>': 1.835820761, '<3-1-1>': 0.113070602, '<3-1-2>': 0, '<3-2-1>': 2.59564996, '<3-2-2>': 17.81313286,
         '<6-1>': 2.841510189, '<6-2>': 3.783835625, '<6-3>': 12.87010673},
        {'RingID': 49, 'z': 7.6792402, 'GroundLevel': 22.26578281, 'WaterLevel': 19.17496046, '<1-1>': 1.396187929,
         '<1-2>': 1.835820776, '<3-1-1>': 0.119540323, '<3-1-2>': 0, '<3-2-1>': 2.531338661, '<3-2-2>': 17.90756575,
         '<6-1>': 2.832521491, '<6-2>': 3.760482296, '<6-3>': 12.87010272},
        {'RingID': 50, 'z': 7.6444238, 'GroundLevel': 22.26057089, 'WaterLevel': 19.17260861, '<1-1>': 1.392380986,
         '<1-2>': 1.835820826, '<3-1-1>': 0.126336885, '<3-1-2>': 0, '<3-2-1>': 2.474495534, '<3-2-2>': 17.99749237,
         '<6-1>': 2.823411615, '<6-2>': 3.738009269, '<6-3>': 12.87008899}
    ]
    df_thickness = pd.DataFrame(thickness_data)

    return df_params, df_thickness


# ==========================================
# 2. Stiffness Calculation Kernel
# ==========================================

def calculate_Eur(layer_params, sigma, layer_type):
    """
    Calculates stiffness (Eur) based on stress level and soil type.

    Parameters:
    layer_params (Series): Soil parameters (c, phi, m, etc.).
    sigma (float): Effective stress for calculation.
    layer_type (str): Soil classification (A, B, or C).

    Returns:
    tuple: (Calculated Eur, Reference Es1_2)
    """
    c = layer_params['c']
    phi = layer_params['phi']
    mu = layer_params['mu']
    m_t = layer_params['m_t']
    m = layer_params['m']

    if layer_type == 'A':
        Es1_2 = layer_params['Es1_2']
        # HSS model adaptation
        term = (c * np.cos(np.deg2rad(phi)) + sigma * np.sin(np.deg2rad(phi))) / \
               (c * np.cos(np.deg2rad(phi)) + 100 * np.sin(np.deg2rad(phi)))
        Eur = Es1_2 * m_t * (term ** m)

    elif layer_type == 'B':
        E0 = layer_params['E0']
        # Conversion from Deformation Modulus to Compression Modulus
        Es1_2 = E0 / (1 - (2 * mu ** 2 / (1 - mu)))
        term = (c * np.cos(np.deg2rad(phi)) + sigma * np.sin(np.deg2rad(phi))) / \
               (c * np.cos(np.deg2rad(phi)) + 100 * np.sin(np.deg2rad(phi)))
        Eur = Es1_2 * m_t * (term ** m)

    elif layer_type == 'C':
        Es1_2 = layer_params['E_rock'] * 1000  # Convert GPa to MPa
        Eur = Es1_2

    else:
        Es1_2 = None
        Eur = 0

    return Eur, Es1_2


# ==========================================
# 3. Main Processing Logic
# ==========================================

def process_pigc_calculation(df_params, df_thickness):
    """
    Main loop to process each ring and calculate PIGC features.
    It iterates through geological layers to integrate stress and stiffness.
    """
    results = []
    R_tunnel = 3.15  # Tunnel Radius (m)

    # Identify layer columns
    layer_cols = [c for c in df_thickness.columns if str(c).startswith('<')]

    print(f"Processing {len(df_thickness)} rings...")

    for i in range(len(df_thickness)):
        row = df_thickness.iloc[i]

        # Geometry
        h = row['GroundLevel'] - (row['z'] + R_tunnel)  # Cover depth C (m)
        w = row['GroundLevel'] - row['WaterLevel']  # Groundwater depth W (m)

        # Initialization
        hi = 0  # Cumulative thickness tracker
        sigma0 = 0  # Static horizontal earth pressure (Overburden)
        sigma0_face = 0  # Static horizontal earth pressure (Face)
        h_face_total = 0  # Cumulative thickness at face
        d_times_t_sum = 0  # Denominator for Beta index

        h_tunnel = h  # Depth to tunnel crown
        h_face = h + 6.3  # Depth to face bottom

        # Temporary Storage
        t_ratio_list = []
        h_ratio_list = []
        Eur_above_list = []
        mu_above_list = []
        Eur_face_list = []  # (layer_name, Eur_face, t_face)

        first_face_layer = True

        # Layer Iteration
        for layer_name in layer_cols:
            ti = row[layer_name]

            # Retrieve parameters
            cell_A = df_params[df_params['LayerName'] == layer_name].iloc[0]
            gamma = cell_A['Rho'] * 9.8
            k0 = cell_A['K0']
            layer_type = cell_A['LayerType']
            mu = cell_A['mu']

            hi_prev = hi
            hi += ti
            ti_remaining = ti

            # --- Overburden Calculation ---
            if hi_prev < h_tunnel:
                t_above = min(ti_remaining, h_tunnel - hi_prev)

                # Accumulate horizontal stress (Bottom Stress Logic)
                sigma0 += k0 * gamma * t_above

                # Calculate Eur using accumulated stress
                Eur, _ = calculate_Eur(cell_A, sigma0, layer_type)

                # Geometric factors
                t_ratio = t_above / h
                h_ratio = (hi_prev + t_above / 2) / h
                d_times_t_sum += t_ratio * h_ratio

                t_ratio_list.append(t_ratio)
                h_ratio_list.append(h_ratio)
                Eur_above_list.append(Eur)
                mu_above_list.append(mu)

                ti_remaining -= t_above
                hi_prev += t_above

            # --- Face Calculation ---
            if hi_prev < h_face and ti_remaining > 0:
                t_face = min(ti_remaining, h_face - hi_prev)

                # Initialize or Accumulate Face Stress
                if first_face_layer:
                    sigma0 += k0 * gamma * t_face
                    sigma0_face = sigma0
                    first_face_layer = False
                else:
                    sigma0_face += k0 * gamma * t_face

                h_face_total += t_face

                Eur_face, _ = calculate_Eur(cell_A, sigma0_face, layer_type)
                Eur_face_list.append((layer_name, Eur_face, t_face))

                ti_remaining -= t_face
                hi_prev += t_face

        # --- Weighted Parameter Calculation ---

        # 1. Overburden (Beta-weighted)
        if d_times_t_sum != 0:
            beta_list = [(t * h_r) / d_times_t_sum for t, h_r in zip(t_ratio_list, h_ratio_list)]
        else:
            beta_list = [0] * len(t_ratio_list)

        Eur_a = sum(beta * Eur for beta, Eur in zip(beta_list, Eur_above_list))
        mu_a = sum(beta * mu_val for beta, mu_val in zip(beta_list, mu_above_list))

        # 2. Face (Thickness-weighted)
        Eur_face_total = sum(Eur * t for _, Eur, t in Eur_face_list)
        Eur_f = Eur_face_total / h_face_total if h_face_total != 0 else 0

        # 3. Face Composite Indicators
        types = {}
        for layer_name, _, t in Eur_face_list:
            cell_C = df_params[df_params['LayerName'] == layer_name].iloc[0]
            soil_type_code = cell_C['LayerType']
            types[soil_type_code] = types.get(soil_type_code, 0) + t

        N_f = len(types)

        # Mixed-Face Condition Ratio (MFC_f)
        total_thickness = sum(types.values())
        if total_thickness > 0 and len(types) > 1:
            sum_abs_diff = sum(abs(types[k1] - types[k2]) for k1, k2 in itertools.combinations(types, 2))
            MFC_f = 1 - sum_abs_diff / ((len(types) - 1) * total_thickness)
        else:
            MFC_f = 0

        # Heterogeneity Index (HI_f)
        Eur_values = []
        for soil_type, thickness in types.items():
            if thickness > 0:
                matching_layers = [layer for layer, _, _ in Eur_face_list
                                   if df_params[df_params['LayerName'] == layer].iloc[0]['LayerType'] == soil_type]
                if matching_layers:
                    layer_name_match = matching_layers[0]
                    cell = df_params[df_params['LayerName'] == layer_name_match].iloc[0]
                    Eur_val, _ = calculate_Eur(cell, sigma0_face, cell['LayerType'])
                    Eur_values.append(Eur_val)

        if len(Eur_values) > 1:
            sum_abs_diff_Eur = sum(abs(Eur_values[x] - Eur_values[y])
                                   for x, y in itertools.combinations(range(len(Eur_values)), 2))
            sum_eur_val = sum(Eur_values)
            HI_f = sum_abs_diff_Eur / ((len(Eur_values) - 1) * sum_eur_val) if sum_eur_val > 0 else 0
        else:
            HI_f = 0

        results.append({
            'RingID': int(row['RingID']),
            'C (m)': round(h, 2),
            'W (m)': round(w, 2),
            'Eur,a (MPa)': round(Eur_a, 2),
            'mu_a': round(mu_a, 3),
            'Eur,f (MPa)': round(Eur_f, 2),
            'MFC_f': round(MFC_f, 4),
            'HI_f': round(HI_f, 4),
            'N_f': N_f
        })

    return pd.DataFrame(results)


# ==========================================
# 4. Execution
# ==========================================

if __name__ == "__main__":
    print("--- PIGC Parameter Calculation Demo ---")

    # Load Data
    df_p, df_t = get_demo_data()
    print(f"Dataset Loaded: {len(df_p)} Layers, {len(df_t)} Rings")

    # Process
    df_results = process_pigc_calculation(df_p, df_t)

    # Display
    print("\n--- Results (First 10 Rings) ---")
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_results.head(10).to_string(index=False))

    print("\n--- Results (Last 5 Rings) ---")
    print(df_results.tail(5).to_string(index=False))