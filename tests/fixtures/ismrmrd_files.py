"""Write small ISMRMRD files and reference values read back with the Python `ismrmrd` package.

Run from the root of this repository with `PYTHONPATH=<MRtwo repository> python tests/fixtures/ismrmrd_files.py`: next to the
installed `mr2` Python package it needs the `tests` folder of that repository.
"""

import dataclasses
import enum
import json
from pathlib import Path

import h5py
import ismrmrd
import numpy as np
from ismrmrd import xsd
from tests.data._IsmrmrdRawTestData import IsmrmrdRawTestData

FOLDER = Path(__file__).parent
FIELDS = (
    'version',
    'flags',
    'measurement_uid',
    'scan_counter',
    'acquisition_time_stamp',
    'physiology_time_stamp',
    'number_of_samples',
    'available_channels',
    'active_channels',
    'channel_mask',
    'discard_pre',
    'discard_post',
    'center_sample',
    'encoding_space_ref',
    'trajectory_dimensions',
    'sample_time_us',
    'position',
    'read_dir',
    'phase_dir',
    'slice_dir',
    'patient_table_position',
    'user_int',
    'user_float',
)
COUNTERS = (
    'kspace_encode_step_1',
    'kspace_encode_step_2',
    'average',
    'slice',
    'contrast',
    'phase',
    'repetition',
    'set',
    'segment',
)


def plain(value: object) -> object:
    """Convert a parsed XML header to nested dicts and lists without unset elements."""
    if dataclasses.is_dataclass(value):
        fields = {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {k: v for k, v in fields.items() if v is not None and v != []}
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, bytes):
        return list(value)
    if isinstance(value, int | float | str) or value is None:
        return value
    return str(value)


def summary(array: np.ndarray) -> dict:
    """Shape, sums and the first and last values of an array as float32 (complex values interleaved)."""
    flat = np.ascontiguousarray(array).view(np.float32).reshape(-1).astype(np.float64)
    return {
        'shape': list(array.shape),
        'sum': float(flat.sum()),
        'abs': float(np.abs(flat).sum()),
        'first': flat[:4].tolist(),
        'last': flat[-4:].tolist(),
    }


def reference(filename: Path, group: str) -> dict:
    """Read a dataset group with the `ismrmrd` package."""
    dataset = ismrmrd.Dataset(filename, group, create_if_needed=False)
    acquisitions = [dataset.read_acquisition(i) for i in range(dataset.number_of_acquisitions())]
    head = {
        name: [[repr(v.item()) for v in np.ravel(getattr(acq.getHead(), name))] for acq in acquisitions]
        for name in FIELDS
    }
    idx = {name: [int(getattr(acq.idx, name)) for acq in acquisitions] for name in COUNTERS}
    idx['user'] = [[int(v) for v in acq.idx.user] for acq in acquisitions]
    result = {
        'group': group,
        'header': plain(xsd.CreateFromDocument(dataset.read_xml_header())),
        'head': head,
        'idx': idx,
        'data': [summary(acq.data) for acq in acquisitions],
        'traj': [summary(acq.traj) for acq in acquisitions],
    }
    dataset.close()
    return result


def rewrite(filename: Path, libver: str = 'earliest', complex_data: bool = False, **options: object) -> None:
    """Write the file again with other HDF5 format and dataset options.

    The Python package stores the data as floats. With `complex_data` it is stored as by the ISMRMRD C library,
    as complex numbers with the members `real` and `imag`.
    """
    with h5py.File(filename, 'r') as file:
        content = {group: {name: dataset[:] for name, dataset in file[group].items()} for group in file}
    if complex_data:
        complex_type = h5py.vlen_dtype(np.dtype([('real', '<f4'), ('imag', '<f4')]))
        for datasets in content.values():
            old = datasets['data']
            new = np.empty(
                old.shape, [('head', old.dtype['head']), ('traj', old.dtype['traj']), ('data', complex_type)]
            )
            new['head'], new['traj'] = old['head'], old['traj']
            new['data'] = [values.view(complex_type.metadata['vlen']) for values in old['data']]
            datasets['data'] = new
    with h5py.File(filename, 'w', libver=libver) as file:
        for group, datasets in content.items():
            for name, values in datasets.items():
                file.create_dataset(
                    f'{group}/{name}', data=values, maxshape=(None,), **(options if name == 'data' else {})
                )


def full_file(filename: Path) -> None:
    """Two dataset groups; the second has all header fields set, a long XML header and acquisitions of any size."""
    rng = np.random.default_rng(0)
    limit = xsd.limitType(minimum=0, maximum=7, center=4)
    parameters = xsd.userParametersType(
        userParameterLong=[
            xsd.userParameterLongType(name='long_a', value=12),
            xsd.userParameterLongType(name='long_b', value=-3),
        ],
        userParameterDouble=[xsd.userParameterDoubleType(name='double_a', value=1.5e-3)],
        userParameterString=[
            xsd.userParameterStringType(name='text', value='a < b & "c"'),
            xsd.userParameterStringType(name='n', value='007'),
        ],
        userParameterBase64=[xsd.userParameterBase64Type(name='bytes', value=b'\x00\x01mr2\xff')],
    )
    encodings = [
        xsd.encodingType(
            trajectory=xsd.trajectoryType(kind),
            encodedSpace=xsd.encodingSpaceType(
                matrixSize=xsd.matrixSizeType(x=2 * n, y=n, z=3),
                fieldOfView_mm=xsd.fieldOfViewMm(x=440.5, y=220.25, z=7.5),
            ),
            reconSpace=xsd.encodingSpaceType(
                matrixSize=xsd.matrixSizeType(x=n, y=n, z=3),
                fieldOfView_mm=xsd.fieldOfViewMm(x=220.25, y=220.25, z=7.5),
            ),
            encodingLimits=xsd.encodingLimitsType(kspace_encoding_step_1=limit, slice=limit, user_3=limit),
            trajectoryDescription=xsd.trajectoryDescriptionType(
                identifier='spiral_1',
                userParameterLong=[xsd.userParameterLongType(name='interleaves', value=16)],
                userParameterDouble=[xsd.userParameterDoubleType(name='MaxGradient_G_per_cm', value=2.4)],
                comment='variable density',
            ),
            parallelImaging=xsd.parallelImagingType(
                accelerationFactor=xsd.accelerationFactorType(kspace_encoding_step_1=2, kspace_encoding_step_2=1),
                calibrationMode=xsd.calibrationModeType('embedded'),
            ),
            echoTrainLength=3,
        )
        for kind, n in (('spiral', 8), ('cartesian', 12))
    ]
    header = xsd.ismrmrdHeader(
        version=2,
        subjectInformation=xsd.subjectInformationType(
            patientName='Phantom^Test', patientWeight_kg=70.5, patientID='0042'
        ),
        studyInformation=xsd.studyInformationType(studyID='1234', studyDescription='a study'),
        measurementInformation=xsd.measurementInformationType(
            measurementID='45087_1_2_3',
            patientPosition=xsd.patientPositionType.HFS,
            protocolName='spiral & more',
            initialSeriesNumber=5,
            relativeTablePosition=xsd.threeDimensionalFloat(x=0.0, y=-1.5, z=20.0),
            measurementDependency=[
                xsd.measurementDependencyType(dependencyType='SenMap', measurementID='45087_1_2_1'),
                xsd.measurementDependencyType(dependencyType='Noise', measurementID='45087_1_2_2'),
            ],
        ),
        acquisitionSystemInformation=xsd.acquisitionSystemInformationType(
            systemVendor='SIEMENS',
            systemModel='Model 3',
            systemFieldStrength_T=2.89362,
            relativeReceiverNoiseBandwidth=0.793,
            receiverChannels=3,
            coilLabel=[xsd.coilLabelType(coilNumber=i, coilName=f'Coil:{i}') for i in range(3)],
            institutionName='Institute',
        ),
        experimentalConditions=xsd.experimentalConditionsType(H1resonanceFrequency_Hz=123194105),
        encoding=encodings,
        sequenceParameters=xsd.sequenceParametersType(
            TR=[8.5, 2000.0],
            TE=[1.2, 3.4, 5.6],
            TI=[150.0],
            flipAngle_deg=[12.0, 180.0],
            sequence_type='Flash',
            echo_spacing=[0.77],
        ),
        userParameters=parameters,
        waveformInformation=[
            xsd.waveformInformationType(
                waveformName='ECG1', waveformType=xsd.waveformInformationTypeWaveformType.ECG, userParameters=parameters
            )
        ],
    )
    filename.unlink(missing_ok=True)
    other = ismrmrd.Dataset(filename, 'calibration', create_if_needed=True)
    conditions = xsd.experimentalConditionsType(H1resonanceFrequency_Hz=63500000)
    other.write_xml_header(xsd.ismrmrdHeader(experimentalConditions=conditions, encoding=[encodings[1]]).toXML('utf-8'))
    other.append_acquisition(ismrmrd.Acquisition.from_array(np.ones((1, 4), np.complex64)))
    other.close()

    dataset = ismrmrd.Dataset(filename, 'measurement', create_if_needed=True)
    dataset.write_xml_header(header.toXML('utf-8'))
    for n_coils, n_samples, n_dims in ((3, 20, 3), (3, 20, 0), (1, 7, 2), (5, 1, 1), (3, 33, 3), (2, 16, 0)):
        data = (rng.standard_normal((n_coils, n_samples)) + 1j * rng.standard_normal((n_coils, n_samples))).astype(
            np.complex64
        )
        integer = lambda bits, size=None: rng.integers(0, 2**bits, size, dtype=np.uint64, endpoint=False)  # noqa: E731
        idx = ismrmrd.EncodingCounters(
            **{name: int(integer(16)) for name in COUNTERS}, user=tuple(integer(16, 8).tolist())
        )
        acquisition = ismrmrd.Acquisition.from_array(
            data,
            rng.standard_normal((n_samples, n_dims)).astype(np.float32) if n_dims else None,
            flags=int(integer(64)),
            measurement_uid=int(integer(32)),
            scan_counter=int(integer(32)),
            acquisition_time_stamp=int(integer(32)),
            physiology_time_stamp=tuple(integer(32, 3).tolist()),
            available_channels=int(integer(16)),
            channel_mask=tuple(integer(64, 16).tolist()),
            discard_pre=int(integer(16)),
            discard_post=int(integer(16)),
            center_sample=int(integer(16)),
            encoding_space_ref=int(integer(16)),
            sample_time_us=float(rng.random()),
            position=tuple(rng.standard_normal(3).tolist()),
            read_dir=tuple(rng.standard_normal(3).tolist()),
            phase_dir=tuple(rng.standard_normal(3).tolist()),
            slice_dir=tuple(rng.standard_normal(3).tolist()),
            patient_table_position=tuple(rng.standard_normal(3).tolist()),
            idx=idx,
            user_int=tuple(integer(31, 8).tolist()),
            user_float=tuple(rng.standard_normal(8).tolist()),
        )
        dataset.append_acquisition(acquisition)
    dataset.close()


if __name__ == '__main__':
    cartesian, radial, full = (FOLDER / f'ismrmrd_{name}.h5' for name in ('cartesian', 'radial', 'full'))
    for path in (cartesian, radial):
        path.unlink(missing_ok=True)
    IsmrmrdRawTestData(
        cartesian,
        matrix_size=8,
        n_coils=3,
        repetitions=2,
        add_bodycoil_acquisitions=True,
        n_separate_calibration_lines=4,
        discard_pre=2,
        discard_post=3,
    )
    IsmrmrdRawTestData(radial, matrix_size=16, n_coils=2, trajectory_type='radial', acceleration=2, vendor='OSI2')
    rewrite(radial, complex_data=True, chunks=(3,), compression='gzip', shuffle=True, fletcher32=True)
    full_file(full)
    rewrite(full, libver='latest', chunks=(4,), compression='gzip')

    references = {
        'cartesian': reference(cartesian, 'dataset'),
        'radial': reference(radial, 'dataset'),
        'full': reference(full, 'measurement'),
        'calibration': reference(full, 'calibration'),
    }
    (FOLDER / 'ismrmrd.json').write_text(json.dumps(references))
    for path in (cartesian, radial, full, FOLDER / 'ismrmrd.json'):
        print(f'wrote {path} ({path.stat().st_size / 1024:.0f} kB)')
