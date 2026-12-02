"""Creation-only packing of component models into one FITS per paper source.

The fitting notebooks need only the resulting ordinary YAML and FITS files.
All sums below are in physical flux/intensity units, before detector folding.
"""
from copy import deepcopy
from pathlib import Path
import shutil

import astropy.units as u
from astropy.io import fits
import numpy as np
from astromodels import ExtendedSource, Gaussian, PointSource, Powerlaw
from astromodels.functions.function import CompositeFunction
from histpy import Axis, HealpixAxis

from cosipy.response.integrals import get_integral_values
from cosipy.response.functions import get_integrated_extended_model
from cosipy.response.functions_3d import get_integrated_extended_model_3d
from cosipy.threeml.custom_functions import GalpropHealpixModel, SpecFromFits

from .source_groups import SOURCE_GROUPS

ENERGY_LIMITS = (100., 10000.)
# Match the published ten-bin response, including its rounded bin edges.
CHECK_EDGES = np.array([100., 158.489, 251.189, 398.107, 630.957, 1000.,
                        1584.89, 2511.89, 3981.07, 6309.57, 10000.])


def _terms(shape):
    if isinstance(shape, CompositeFunction) and shape._operation == '+':
        return _terms(shape._f1) + _terms(shape._f2)
    return [shape]


def _write_spectrum(shapes, path):
    """Preserve native samples; finely tabulate analytic/mixed spectra as needed."""
    from .generation import write_spectral_template
    shapes = [term for shape in shapes for term in _terms(shape)]
    if len(shapes) == 1 and isinstance(shapes[0], SpecFromFits):
        shape = shapes[0]
        shape._load_table()
        write_spectral_template(path, shape._energy_keV,
                                shape.K.value * shape._flux_per_keV)
        return SpecFromFits(fits_file=str(path), interpolation=shape.interpolation.value)
    if len(shapes) == 1 and isinstance(shapes[0], Powerlaw):
        # A power law is represented exactly by LOGLOG interpolation.
        grid = np.geomspace(*ENERGY_LIMITS, 101)
        write_spectral_template(path, grid, np.asarray(shapes[0](grid), float))
        return SpecFromFits(fits_file=str(path), interpolation='LOGLOG')

    nodes = [CHECK_EDGES]
    for shape in shapes:
        if isinstance(shape, SpecFromFits):
            shape._load_table()
            energy = shape._energy_keV
            # Avoid interpolating across the boundary of a finite-support table.
            nodes.extend([energy, np.nextafter(energy[[0, -1]], [0., np.inf])])
        elif isinstance(shape, Gaussian):
            nodes.append(shape.mu.value + shape.sigma.value * np.linspace(-10., 10., 4097))
        else:
            raise ValueError(f'Unsupported spectrum in one-file packing: {type(shape).__name__}')
    grid = np.unique(np.concatenate(nodes))
    grid = grid[(grid >= ENERGY_LIMITS[0]) & (grid <= ENERGY_LIMITS[1])]

    def evaluate(energy):
        return sum((np.asarray(shape(energy), float) for shape in shapes),
                   start=np.zeros_like(energy))

    values = evaluate(grid)
    # Sums of log-log spectra are not generally one power law between knots.
    # Refine only where linear interpolation would change their shape.
    for _ in range(20):
        middle = .5 * (grid[:-1] + grid[1:])
        exact = evaluate(middle)
        approximate = .5 * (values[:-1] + values[1:])
        tolerance = 2.e-7 * np.maximum(exact, max(values.max(), 1.e-99) * 1.e-12)
        refine = (np.abs(exact - approximate) > tolerance) & (middle > grid[:-1]) & (middle < grid[1:])
        if not refine.any():
            break
        grid = np.unique(np.r_[grid, middle[refine]])
        values = evaluate(grid)
    else:
        raise ValueError('Spectral interpolation did not reach the packing tolerance')
    write_spectral_template(path, grid, values)
    return SpecFromFits(fits_file=str(path), interpolation='LINLIN')


def _write_spatial_sum(sources, path, image_axis):
    """Sum the full energy-dependent sky intensities, preserving all morphologies."""
    models = [source.spatial_shape for source in sources]
    if not all(isinstance(shape, GalpropHealpixModel) for shape in models):
        raise ValueError('Grouped spatial models require common 2D morphology or HEALPix maps')
    for shape in models:
        if not shape._file_loaded:
            shape.load_file(shape._fitsfile)
        if shape.nside != image_axis.nside:
            raise ValueError('Spatial template and image pixelizations differ')
    grid = np.unique(np.concatenate([shape.energy.to_value(u.MeV) for shape in models]))
    lon, lat = image_axis.pix2ang(np.arange(image_axis.npix), lonlat=True)
    unit = (u.MeV * u.s * u.cm**2 * u.sr)**-1
    intensity = sum((shape.evaluate(lon, lat, grid * u.MeV, shape.K.value).to_value(unit)
                     for shape in models), start=np.zeros((image_axis.npix, grid.size)))
    columns = [fits.Column(name=f'ENERGY{i:03d}', format='D',
                           unit='ph cm-2 s-1 sr-1 MeV-1', array=intensity[:, i])
               for i in range(grid.size)]
    skymap = fits.BinTableHDU.from_columns(columns, name='SKYMAP')
    skymap.header['NSIDE'] = image_axis.nside
    skymap.header['ORDERING'] = 'RING'
    skymap.header['COORDSYS'] = 'GAL'
    energies = fits.BinTableHDU.from_columns([
        fits.Column(name='ENERGY', format='D', unit='MeV', array=grid),
    ], name='ENERGIES')
    fits.HDUList([fits.PrimaryHDU(), skymap, energies]).writeto(path)
    shape = GalpropHealpixModel()
    shape._fitsfile = str(path)
    result = ExtendedSource(path.stem, spatial_shape=shape)
    result.spectrum.main.Constant.k.unit = 1 / (u.cm**2 * u.s * u.keV)
    return result


def _relative_error(actual, expected):
    scale = max(float(np.max(np.abs(expected))), 1.e-99)
    relevant = np.abs(expected) > scale * 1.e-10
    relative = float(np.max(np.abs(actual[relevant] / expected[relevant] - 1.))) if relevant.any() else 0.
    if not np.allclose(actual, expected, rtol=2.e-6, atol=scale * 1.e-11):
        raise ValueError(f'Grouping changed photon-bin integrals (maximum relative error {relative:.3g})')
    return relative


def pack_paper_sources(component_catalog, output_directory):
    """Return 44 single-component models and per-source flux-closure diagnostics."""
    from .generation import _filename
    from astromodels import Model
    output_directory = Path(output_directory)
    image_axis = HealpixAxis(nside=8, scheme='ring', coordsys='galactic', label='NuLambda')
    energy_axis = Axis(CHECK_EDGES, unit=u.keV, label='Ei')
    expected_members = [member for members in SOURCE_GROUPS.values() for member in members]
    if set(expected_members) != set(component_catalog.sources) or len(expected_members) != len(set(expected_members)):
        raise ValueError('Paper grouping must retain every input source exactly once')

    def integrated(source):
        if isinstance(source, PointSource):
            return sum((get_integral_values(component.shape, CHECK_EDGES)
                        for component in source.components.values()), start=np.zeros(10))
        if source.spatial_shape.n_dim == 3:
            return np.asarray(get_integrated_extended_model_3d(source, image_axis, energy_axis).contents)
        return np.asarray(get_integrated_extended_model(source, image_axis, energy_axis).contents)

    packed, diagnostics = [], []
    for name, members in SOURCE_GROUPS.items():
        sources = [component_catalog.sources[member] for member in members]
        first = sources[0]
        path = output_directory / _filename(name)
        if isinstance(first, PointSource):
            if any(not isinstance(source, PointSource) or
                   source.position.sky_coord.separation(first.position.sky_coord).to_value(u.deg) > 1.e-7
                   for source in sources):
                raise ValueError(f'Point-source components have different positions: {name}')
            shapes = [component.shape for source in sources for component in source.components.values()]
            spectrum = _write_spectrum(shapes, path)
            pos = first.position.sky_coord.galactic
            result = PointSource(name, l=pos.l.deg, b=pos.b.deg, spectral_shape=spectrum)
        elif first.spatial_shape.n_dim == 2 and all(
                source.spatial_shape.to_dict() == first.spatial_shape.to_dict() for source in sources):
            shapes = [component.shape for source in sources for component in source.components.values()]
            spectrum = _write_spectrum(shapes, path)
            result = ExtendedSource(name, spatial_shape=deepcopy(first.spatial_shape), spectral_shape=spectrum)
        elif len(sources) == 1 and isinstance(first.spatial_shape, GalpropHealpixModel):
            shutil.copy2(first.spatial_shape._fitsfile, path)
            spatial = GalpropHealpixModel()
            spatial._fitsfile = str(path)
            spatial.K.value = first.spatial_shape.K.value
            result = ExtendedSource(name, spatial_shape=spatial)
            result.spectrum.main.Constant.k.unit = 1 / (u.cm**2 * u.s * u.keV)
        else:
            result = _write_spatial_sum(sources, path, image_axis)
        expected = sum((integrated(source) for source in sources))
        error = _relative_error(integrated(result), expected)
        diagnostics.append(dict(source=name, members=members, model_file=path.name,
                                max_bin_relative_error=error))
        packed.append(result)
    model = Model(*packed)
    for parameter in model.parameters.values():
        parameter.fix = True
    if (len(model.point_sources), len(model.extended_sources)) != (30, 14):
        raise ValueError('Expected 30 point and 14 extended/diffuse paper sources')
    return model, diagnostics
