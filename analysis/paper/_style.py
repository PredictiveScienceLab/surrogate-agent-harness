"""Shared bits for the paper's figure scripts: seaborn default palette, arm names, rcParams."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:  # seaborn's default palette; same hex values as a fallback when seaborn is absent
    import seaborn as sns
    PALETTE = sns.color_palette().as_hex()
except ImportError:
    PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
ARMS = ("bare", "guided", "planning")
ARM_COLOR = dict(zip(ARMS, PALETTE))
ARM_LABEL = {"bare": "Bare", "guided": "Guided", "planning": "Planning"}
INK, INK2, BASELINE = "#0b0b0b", "#52514e", "#c3c2b7"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                     # paper figures are PDF; any raster inside (imshow) is resampled at >= 300 dpi
                     "savefig.dpi": 300})
