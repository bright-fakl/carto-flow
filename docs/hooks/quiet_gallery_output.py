"""mkdocs hook: keep progress bars and warnings out of the gallery pages.

mkdocs-gallery runs the examples in the build process and copies everything they write to stdout and stderr into the
page. What an example prints is kept.
"""

import warnings

from tqdm.std import tqdm

_init = tqdm.__init__


def _disabled(self, *args, **kwargs):
    # carto-flow passes ``disable`` itself, so TQDM_DISABLE has no effect
    kwargs["disable"] = True
    _init(self, *args, **kwargs)


tqdm.__init__ = _disabled

# warnings raised by an example, by carto-flow called from it, and by plt.show with the Agg backend
warnings.filterwarnings("ignore", module=r"__main__")
warnings.filterwarnings("ignore", category=UserWarning, module=r"carto_flow(\..*)?")
warnings.filterwarnings("ignore", message=r"The 'shapely\.geos' module is deprecated", category=DeprecationWarning)
