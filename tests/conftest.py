import pytest

from mp3 import chunking
from mp3.schemas import Page

TEXT = (
    "Bonsai keeps the IFC file as the model. A wall is an IfcWall with a type, a material and a storey. "
    "Walls are drawn with the Wall tool in the toolbar.\n"
    "Slabs follow the walls when you select them first. The Slab tool traces the outline. "
    "Roofs use the Roof tool and a slope angle.\n\n"
    "Georeferencing places the model on Earth. Set the map conversion in the Georeferencing panel. "
    "The eastings and northings come from the survey.\n"
    "Clash detection compares two groups of elements. Clash sets are saved in the project. "
    "BCF topics record each issue for the design team.\n\n"
    "Schedules list elements in a table. A schedule is built from a spreadsheet template. "
    "Sheets hold drawings and schedules together for printing."
)


@pytest.fixture(autouse=True)
def _approx_tokens():
    chunking.set_token_counter("approx")  # tests run offline
    yield
    chunking.set_token_counter("tiktoken")


@pytest.fixture
def doc():
    parts = TEXT.split("\n\n")
    pages, pos = [], 0
    for i, p in enumerate(parts, start=1):
        pages.append(Page(number=i, text=p, start_char=pos))
        pos += len(p) + 2
    return TEXT, pages
