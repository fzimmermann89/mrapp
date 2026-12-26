"""Write the demo measurement of the app from a scan of the IBT data of the A4IM project (zenodo.org/records/18847561).

Usage: python demo.py <Subject01-Brain-T2_average0.h5> [file, default public/demo/brain.h5]

Keeps the middle slice without readout oversampling, every second phase encoding line and 24 lines in the centre.
Needs `ismrmrd` and `numpy`.
"""

import sys
from pathlib import Path

import ismrmrd
import numpy as np

ACCELERATION, CALIBRATION = 2, 24

source = ismrmrd.Dataset(sys.argv[1], create_if_needed=False)
header = ismrmrd.xsd.CreateFromDocument(source.read_xml_header())
encoding = header.encoding[0]
centre = encoding.encodingLimits.kspace_encoding_step_1.center
middle = encoding.encodingLimits.slice.maximum // 2
encoding.encodedSpace.matrixSize.x //= 2
encoding.encodedSpace.fieldOfView_mm.x /= 2
encoding.encodingLimits.slice.maximum = encoding.encodingLimits.slice.center = 0

path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / 'public/demo/brain.h5'
path.unlink(missing_ok=True)
target = ismrmrd.Dataset(path)
target.write_xml_header(ismrmrd.xsd.ToXML(header))
for index in range(source.number_of_acquisitions()):
    acquisition = source.read_acquisition(index)
    line = acquisition.idx.kspace_encode_step_1 - centre
    if acquisition.idx.slice != middle or (line % ACCELERATION and abs(line) >= CALIBRATION // 2):
        continue
    samples = acquisition.data.shape[-1]
    image = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(acquisition.data, -1)), -1)[:, samples // 4 : -(samples // 4)]
    data = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(image, -1)), -1).astype(np.complex64)
    acquisition.resize(samples // 2, acquisition.active_channels, acquisition.trajectory_dimensions)
    acquisition.center_sample //= 2
    acquisition.idx.slice = 0
    acquisition.data[:] = data
    target.append_acquisition(acquisition)
print(f'{path}: {target.number_of_acquisitions()} readouts')
target.close()
print(path.stat().st_size, 'bytes')
