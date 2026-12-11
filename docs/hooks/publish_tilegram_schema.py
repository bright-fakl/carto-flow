"""mkdocs hook: publish the tilegram JSON Schema of the package at ``schema/tilegram.schema.json``."""

from pathlib import Path

from mkdocs.structure.files import File

SCHEMA = Path(__file__).parents[2] / "src" / "carto_flow" / "symbol_cartogram" / "tilegram.schema.json"


def on_files(files, config):
    files.append(File.generated(config, "schema/tilegram.schema.json", abs_src_path=str(SCHEMA)))
    return files
