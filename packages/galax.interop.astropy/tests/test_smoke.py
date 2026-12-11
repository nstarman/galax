"""The astropy interop distribution registers itself and converts."""

from importlib.metadata import entry_points

import astropy.units as apyu
import pytest

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp


@pytest.mark.parametrize(
    ("group", "value"),
    [
        ("galax.coordinates.interop", "galax.interop.astropy.coordinates"),
        ("galax.potential.interop", "galax.interop.astropy.potential"),
        ("galax.dynamics.interop", "galax.interop.astropy.dynamics"),
    ],
)
def test_declares_its_entry_points(group: str, value: str) -> None:
    """All three groups must name this distribution's modules."""
    eps = {ep.name: ep.value for ep in entry_points(group=group)}
    assert eps.get("astropy") == value, f"{group} missing astropy entry point"


def test_registration_actually_happened() -> None:
    """Assert behaviour, not import.

    An entry point that loads but registers nothing produces silence, so
    checking the module imported is not evidence the interop works.

    The load-bearing assertion is that the result is a *unxt* quantity rather
    than an astropy one: that is what shows the astropy inputs were converted
    into galax's own types and evaluated, not merely passed through. Checking
    only that something non-`None` came back would pass on a pass-through.
    """
    pot = gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"), units="galactic"
    )
    got = pot.potential(
        apyu.Quantity([8.0, 0.0, 0.0], "kpc"), apyu.Quantity(0.0, "Gyr")
    )

    assert isinstance(got, u.quantity.AbstractQuantity)
    assert not isinstance(got, apyu.Quantity)

    # Converted into the potential's own unit system, not left in the input's.
    assert u.dimension_of(got) == u.dimension("specific energy")
    assert got.unit == pot.units["specific energy"]

    # A Hernquist well is finite and negative everywhere outside the origin,
    # so this also catches a conversion that silently produced nan.
    assert got.shape == ()
    assert float(got.value) < 0


@pytest.fixture
def bar() -> gp.AbstractPotential:
    """Build a time-dependent potential, so a wrongly scaled ``t`` shows."""
    return gp.MonariEtAl2016BarPotential(
        R0=u.Q(8, "kpc"),
        v0=u.Q(220, "km/s"),
        Rb=u.Q(3.5, "kpc"),
        Omega=u.Q(52.2, "km/(s kpc)"),
        units="galactic",
    )


Q_APY = apyu.Quantity([[8.0, 1.0, 0.5], [6.0, 2.0, 0.3]], "kpc")
T_APY = apyu.Quantity([1.0, 2.0], "Gyr")  # 1000 Myr, not 1 Myr


@pytest.mark.parametrize("method", ["potential", "density", "gradient", "hessian"])
def test_astropy_time_keyword_matches_positional(
    bar: gp.AbstractPotential, method: str
) -> None:
    """``t=`` as a keyword must reach the astropy overload, as positional does.

    Regression: the keyword-only array overloads were jitted, which turned the
    astropy inputs into tracers, so they were evaluated as bare arrays (unitless,
    t read as being in the potential's units).
    """
    fn = getattr(bar, method)
    want = fn(Q_APY, T_APY)
    got = fn(Q_APY, t=T_APY)

    assert isinstance(got, u.quantity.AbstractQuantity)
    assert u.dimension_of(got) == u.dimension_of(want)
    assert got.shape == want.shape
    assert jnp.allclose(
        u.ustrip(AllowValue, want.unit, got), u.ustrip(AllowValue, want.unit, want)
    )


def test_astropy_call_matches_potential(bar: gp.AbstractPotential) -> None:
    """``pot(q, t)`` returns what ``pot.potential(q, t)`` does."""
    want = bar.potential(Q_APY, T_APY)
    got = bar(Q_APY, T_APY)

    assert isinstance(got, u.quantity.AbstractQuantity)
    assert got.unit == bar.units["specific energy"]
    assert jnp.allclose(
        u.ustrip(AllowValue, want.unit, got), u.ustrip(AllowValue, want.unit, want)
    )


def test_astropy_time_is_converted_to_potential_units(
    bar: gp.AbstractPotential,
) -> None:
    """The time unit matters: 1 Gyr and 1000 Myr agree, 1 Gyr and 1 Myr do not."""
    gyr = bar.potential(Q_APY, t=apyu.Quantity(1.0, "Gyr"))
    myr = bar.potential(Q_APY, t=apyu.Quantity(1000.0, "Myr"))
    wrong = bar.potential(Q_APY, t=apyu.Quantity(1.0, "Myr"))

    assert jnp.allclose(
        u.ustrip(AllowValue, gyr.unit, myr), u.ustrip(AllowValue, gyr.unit, gyr)
    )
    assert not jnp.allclose(
        u.ustrip(AllowValue, gyr.unit, wrong), u.ustrip(AllowValue, gyr.unit, gyr)
    )
