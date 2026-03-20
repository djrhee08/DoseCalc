import torch
from pydosert import DoseEngine
from pydosert.data import MachineConfig, loaders
from pydosert.data.beam import BeamSequence
import pydicom
import numpy as np
from pydicom.uid import generate_uid
from pydosert.data.loaders import resample_image_to_spacing, center_crop_axial
from pydosert.data.utils.dicom_utils import load_ct_series
from pydosert.objectives.metrics import result_validation
from pydosert.data import OptimizationConfig


# Setup device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

# Load machine configuration (linear accelerator parameters)
machine_config = MachineConfig(
    preset="src/pydosert/data/machine_presets/umea_6MV.json"
)

# Load patient DICOM data (CT, RTPLAN, RTDOSE, RTSTRUCT)
patient, beam_sequences = loaders.load_dicom(
    ct_folder="data_dcm/test/CT/",
    dose_path="data_dcm/test/plan0/rtdose.dcm",
    plan_path="data_dcm/test/plan0/rtplan.dcm",
    struct_path="data_dcm/test/CT/rts.dcm",
    struct_names=["External"], #["CTV", "PTV", "Bladder", "Rectum", ],
    use_delivery=True  # Use actual delivery MUs from plan
)

# Combine beam sequences if multiple arcs
beam_sequence = BeamSequence.from_beams(
    [beam for bs in beam_sequences for beam in bs]
)

# Move data to device
patient = patient.to(device).to(dtype)
beam_sequence = beam_sequence.to(device).to(dtype)

# Get density image (masked by external contour)
density_image = torch.where(
    patient.structures["External"],
    patient.density_image,
    0.0
)

# Apply electron density overrides from ROIPhysicalPropertiesSequence
for struct_name, rel_electron_density in patient.electron_densities.items():
    if struct_name in patient.structures:
        density_image = torch.where(
            patient.structures[struct_name],
            torch.tensor(rel_electron_density, dtype=density_image.dtype, device=density_image.device),
            density_image
        )

# Initialize dose engine
dose_engine = DoseEngine(
    kernel_size=251,  # Size of pencil beam kernel (larger = more accurate, slower)
    dose_grid_spacing=patient.resolution,  # Voxel spacing (mm)
    dose_grid_shape=density_image.shape,  # Grid dimensions
    machine_config=machine_config,
    beam_template=beam_sequence,
    device=device,
    dtype=dtype
)

# Calibrate dose engine to match machine output
dose_engine.calibrate(
    calibration_mu=machine_config.calibration_mu,
    original_beam_template=beam_sequence
)

# Calculate dose
dose_pred = dose_engine.compute_dose_sequential(
    beam_sequence,
    density_image=density_image
)

# Mask dose to external contour and all electron density override structures
dose_mask = patient.structures["External"].clone()
for struct_name in patient.electron_densities:
    if struct_name in patient.structures:
        dose_mask = dose_mask | patient.structures[struct_name]
dose_pred = torch.where(dose_mask, dose_pred[0], 0.0)

# Visualize
#from pydosert.utils.plotting import quick_plot
#quick_plot(patient, dose_pred, title="Predicted Dose Distribution")

# Load clinical objectives from preset
optimization = OptimizationConfig.from_json(
    "src/pydosert/data/optimization_presets/gold-atlas.json"
)

# Validate calculated dose against reference
results = result_validation(
    patient,
    machine_config,
    beam_sequence,
    dose_pred,
    optimization,
    compute_gamma=True,  # Gamma index analysis
    compute_clinical_criteria=True,  # DVH constraint checking
    gamma_threshold_distance=2.0,  # mm
    gamma_threshold_dose=2.0  # %
)

# Print results
if "gamma_pass_rate" in results:
    print(f"Gamma pass rate (2%/2mm): {results['gamma_pass_rate']:.2%}")

if "clinical_criteria" in results:
    print(f"Clinical criteria passed: {results['clinical_criteria']['passed_test']:.1%}")



# Save dose_pred as DICOM RTDOSE
# Re-derive the resampled+cropped CT origin (Patient doesn't store it)
ct_sitk, _ = load_ct_series("data_dcm/test/CT/")
ct_resampled = resample_image_to_spacing(ct_sitk, new_spacing=(2.0, 2.0, 2.0))
ct_cropped = center_crop_axial(ct_resampled, max_size_cm=40.0)
origin_xyz = ct_cropped.GetOrigin()  # (x, y, z) in mm

# Clone the reference RTDOSE to inherit plan-linkage metadata
ref_ds = pydicom.dcmread("data_dcm/test/plan0/rtdose.dcm")

# Convert dose_pred (Gy) to uint32 with a dose grid scaling factor
dose_np = dose_pred.detach().cpu().numpy().astype(np.float64)
max_val = float(dose_np.max())
scaling = max_val / (2**32 - 1) if max_val > 0 else 1.0
dose_int = (dose_np / scaling).astype(np.uint32)

D, H, W = dose_pred.shape  # (z, y, x)
z_spacing, y_spacing, x_spacing = patient.resolution

ref_ds.PixelData = dose_int.tobytes()
ref_ds.DoseGridScaling = scaling
ref_ds.DoseType = "PHYSICAL"
ref_ds.BitsAllocated = 32
ref_ds.BitsStored = 32
ref_ds.HighBit = 31
ref_ds.PixelRepresentation = 0          # unsigned int
ref_ds.Rows = H
ref_ds.Columns = W
ref_ds.NumberOfFrames = D
ref_ds.PixelSpacing = [y_spacing, x_spacing]
ref_ds.SliceThickness = z_spacing
ref_ds.GridFrameOffsetVector = [i * z_spacing for i in range(D)]
ref_ds.ImagePositionPatient = [origin_xyz[0], origin_xyz[1], origin_xyz[2]]
ref_ds.SOPInstanceUID = generate_uid()

output_path = "data_dcm/test/plan0/rtdose_pred.dcm"
ref_ds.save_as(output_path)
print(f"Saved predicted dose to {output_path}")