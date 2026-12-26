"""Write small Siemens Twix and MR2 files and the values the Python package reads from them.

Run from the root of this repository with `PYTHONPATH=<MRtwo repository> python tests/fixtures/twix_mr2_files.py`: next to the
installed `mr2` Python package it needs the `tests` folder of that repository.
"""

import json
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from dump import dump
from ismrmrd_files import COUNTERS, FIELDS, plain, summary
from mr2.data import CsmData, KData, read_twix
from mr2.data.traj_calculators import KTrajectoryCartesian
from tests.data.test_twix import _PROTOCOL, make_measurement, make_preamble, make_raid, make_scan

FOLDER = Path(__file__).parent
PROTOCOL = _PROTOCOL.replace(
    b'### ASCCONV END',
    b"""lContrasts = 2
alTE[1] = 3200
alTE[2] = 9000
alTR[0] = 50000
alTI[0] = 7000
adFlipAngleDegree[0] = 30
sFastImaging.lTurboFactor = 4
sKSpace.ucTrajectory = 0x1
sFastImaging.lEchoSpacing = 0
tProtocolName = ""Protocol with spaces""
### ASCCONV END
tProtocolName = "outside block"
""",
)
DICOM = b"""<ParamString."ManufacturersModelName"> { "Test scanner" }
<ParamString."tPatientName"> { "Example Person" }
<ParamString."tPatientPosition"> { "FFS" }
"""
MEAS = (
    b'<ParamLong."ucSequenceType">{ 0x8 } <ParamDouble."lEchoSpacing">{ <Precision> 6 8.5e2 } '
    b'<ParamLong."iPEFTLength">{ 8 } <ParamLong."iNoOfFourierColumns">{ 6 }'
)
VOLUME = _PROTOCOL.replace(
    b'### ASCCONV END',
    b'sKSpace.ucDimension = 0x4\nsKSpace.lPartitions = 6\nsKSpace.lImagesPerSlab = 4\n### ASCCONV END',
)


def scan(vb: bool, line: int, flags: int = 0) -> bytes:
    """One readout with ICE parameters, time since RF, an oblique orientation and a table position."""
    data = bytearray(make_scan(vb, line, flags))
    struct.pack_into('<7H', data, 80 if vb else 128, *range(1, 8))
    struct.pack_into('<I', data, 72 if vb else 92, 1234 + line)
    struct.pack_into('<7f', data, 96 if vb else 100, 1.5, -2, 3 + line, 0.5, 0.1 * line, -0.7, 0.3)
    if vb:
        struct.pack_into('<H', data, 126, 17)
    else:
        struct.pack_into('<8H', data, 144, *range(11, 19))
        struct.pack_into('<3i', data, 24, 1, -2, 30)
    return bytes(data)


def reference(path: Path, measurement: int) -> dict:
    """Header and acquisitions of a measurement, as in `ismrmrd_files.reference`."""
    header, acquisitions = read_twix(path, measurement=measurement)
    acquisitions = list(acquisitions)
    head = {
        name: [[repr(v.item()) for v in np.ravel(getattr(acq.getHead(), name))] for acq in acquisitions]
        for name in FIELDS
    }
    idx = {name: [int(getattr(acq.idx, name)) for acq in acquisitions] for name in COUNTERS}
    idx['user'] = [[int(v) for v in acq.idx.user] for acq in acquisitions]
    return {
        'header': plain(header),
        'head': head,
        'idx': idx,
        'data': [summary(acq.data) for acq in acquisitions],
        'traj': [summary(acq.traj) for acq in acquisitions],
    }


def tensors(kdata: KData) -> dict:
    """Data, trajectory and acquisition information."""
    info = kdata.header.acq_info
    return {
        'data': kdata.data,
        'kz': kdata.traj.kz,
        'ky': kdata.traj.ky,
        'kx': kdata.traj.kx,
        'k1': info.idx.k1,
        'flags': info.flags,
        'time': info.acquisition_time_stamp,
        'physiology': info.physiology_time_stamps.timestamp0,
        'dwell': info.sample_time_us,
        'orientation': info.orientation.as_matrix(),
        'position': torch.stack(torch.broadcast_tensors(*info.position.zyx)),
        'table': torch.stack(torch.broadcast_tensors(*info.patient_table_position.zyx)),
        'user': torch.stack(torch.broadcast_tensors(info.user.int0, info.user.int7, info.user.float0, info.user.float7)),
    }


def scalars(kdata: KData) -> dict:
    """Header fields that are no tensors."""
    header = kdata.header
    names = ('te', 'ti', 'tr', 'fa', 'echo_spacing', 'echo_train_length', 'sequence_type', 'model', 'vendor')
    names += ('protocol_name', 'measurement_id', 'patient_name', 'lamor_frequency_proton')
    result = {name: getattr(header, name) for name in names}
    result |= {name: getattr(header, name).value for name in ('trajectory_type', 'patient_position')}
    result |= {name: getattr(header, name).zyx for name in ('recon_matrix', 'encoding_matrix', 'recon_fov', 'encoding_fov')}
    return result


if __name__ == '__main__':
    vb, vd = FOLDER / 'twix_vb.dat', FOLDER / 'twix_vd.dat'
    buffers = b''.join(
        name + b'\0' + struct.pack('<I', len(data)) + data
        for name, data in [(b'MeasYaps', PROTOCOL), (b'Unknown', b'skipped'), (b'Dicom', DICOM), (b'Meas', MEAS)]
    )
    scans = scan(True, 0, 1 << 25) + scan(True, 1, (1 << 22) | (1 << 23)) + scan(True, 0, 1 << 28) + scan(True, 0, 1)
    vb.write_bytes(struct.pack('<II', 8 + len(buffers), 4) + buffers + scans)
    volume = make_scan(False, 0, 1 << 5) + scan(False, 0, 1 << 25) + scan(False, 1, 1 << 24) + scan(False, 0) + scan(False, 0, 1)
    vd.write_bytes(make_raid(make_measurement(False, 0), make_preamble(VOLUME) + volume))

    kdata = {path: KData.from_file(path, KTrajectoryCartesian()) for path in (vb, vd)}
    saved = kdata[vd]
    saved.header.trajectory = None
    saved.traj.repeat_detection_tolerance = None  # fields that are None are not saved
    saved.header.patient_name = 'Jörg Müller'
    saved.header.datetime = datetime(2026, 3, 4, 8, 30, 11)
    saved.save_as_mr2(FOLDER / 'kdata.mr2')
    maps = torch.randn(1, 2, 1, 2, 3, generator=torch.Generator().manual_seed(0), dtype=torch.complex64)
    csm = CsmData.from_tensor_and_kheader(maps, saved[..., :1, :].header)
    csm.save_as_mr2(FOLDER / 'csm.mr2')

    references = {'vb': reference(vb, -1), 'vd': reference(vd, -1), 'vd_first': reference(vd, 0)}
    references['kdata'] = {'vb': scalars(kdata[vb]), 'vd': scalars(kdata[vd]) | {'datetime': saved.header.datetime.timestamp()}}
    (FOLDER / 'twix.json').write_text(json.dumps(references))
    values = {f'{path.stem[5:]}_{name}': value for path in (vb, vd) for name, value in tensors(kdata[path]).items()}
    dump('files', csm=csm.data, csm_orientation=csm.header.orientation.as_matrix(), **values)
    for path in (vb, vd, FOLDER / 'kdata.mr2', FOLDER / 'csm.mr2', FOLDER / 'twix.json'):
        print(f'wrote {path} ({path.stat().st_size / 1024:.0f} kB)')
