
from src.data_loader import College
from src.chromosome import Gene
from src.constraints import assess

c = College()


def collision(second, kind):
    errors, _ = assess(c, {"S00A-0": Gene(1, "R2"), second: Gene(1, "R2")})
    assert kind in [k for k, _ in errors]


def test_faculty():
    collision("S00B-0", "Faculty")


def test_room():
    collision("S10A-0", "Room")


def test_division():
    collision("S01A-0", "Division")


def test_capacity():
    assert "Capacity" in c.errors(c.events["S00B-0"], Gene(1, "R0"))


def test_free():
    assert "Unavailable" in c.errors(c.events["S00A-0"], Gene(0, "R2"))


def test_lab():
    assert "Room type" in c.errors(c.events["S05A-0"], Gene(1, "R2"))


def test_lunch():
    assert "Break or boundary" in c.errors(c.events["S05A-0"], Gene(2, "R10"))


def test_unknown_room():
    assert "Unknown room" in c.errors(c.events["S00A-0"], Gene(1, "UNKNOWN"))


def test_unknown_slot():
    assert "Unknown slot" in c.errors(c.events["S00A-0"], Gene(99, "R2"))
