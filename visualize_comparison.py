import numpy as np
import SimpleITK as sitk
import pydicom
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from pathlib import Path
import glob

def load_dose(path):
    """Load RTDOSE file using SimpleITK and apply DoseGridScaling from pydicom."""
    ds = pydicom.dcmread(path)
    scaling = float(ds.DoseGridScaling)
    
    # Use SimpleITK to get geometry correctly
    itk_img = sitk.ReadImage(str(path))
    itk_img = sitk.Cast(itk_img, sitk.sitkFloat32) * scaling
    return itk_img

def resample_image(source_img, reference_img, is_label=False):
    """Resample source_img into the physical space of reference_img."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_img)
    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(source_img)

def load_ct(folder_path):
    """Load CT DICOM series using SimpleITK with standardized orientation."""
    reader = sitk.ImageSeriesReader()
    # Filter for CT files only to avoid non-image files like rtstruct
    files = glob.glob(str(folder_path / "*.dcm"))
    files = [f for f in files if "CT" in Path(f).name.upper()]
    
    if not files:
        print(f"Warning: No CT DICOM files found in {folder_path}")
        return None
        
    # Sort files by Z position for consistent loading
    def get_z(f):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            return float(ds.ImagePositionPatient[2])
        except:
            return 0
    files.sort(key=get_z)
    
    print(f"Loading {len(files)} CT slices.")
    reader.SetFileNames(files)
    img = reader.Execute()
    
    # Orient to LPS (Left-Posterior-Superior) which is standard for DICOM
    img = sitk.DICOMOrient(img, 'LPS')
    return img

def main():
    dose_path = Path("data_dcm/test/plan0/rtdose.dcm")
    pred_path = Path("data_dcm/test/plan0/rtdose_pred.dcm")
    ct_folder = Path("data_dcm/test/CT")
    
    if not dose_path.exists() or not pred_path.exists():
        print(f"Error: Could not find dose files at {dose_path} and {pred_path}")
        return

    print(f"Loading {dose_path}...")
    dose_itk = load_dose(dose_path)
    # Standardize dose orientation
    dose_itk = sitk.DICOMOrient(dose_itk, 'LPS')
    
    print(f"Loading {pred_path}...")
    pred_itk = load_dose(pred_path)
    pred_itk = sitk.DICOMOrient(pred_itk, 'LPS')
    
    ct_itk = None
    if ct_folder.exists():
        print(f"Loading CT from {ct_folder}...")
        try:
            ct_itk = load_ct(ct_folder)
            if ct_itk:
                print(f"CT Size: {ct_itk.GetSize()}, Direction: {ct_itk.GetDirection()}")
        except Exception as e:
            print(f"Warning: Could not load CT: {e}")
    else:
        print(f"Warning: CT folder {ct_folder} does not exist!")

    # Reference grid for everything will be the DOSE grid
    ref_itk = dose_itk

    # Check if pred_dose has the same grid as ref_dose
    if pred_itk.GetSize() != ref_itk.GetSize() or \
       not np.allclose(pred_itk.GetSpacing(), ref_itk.GetSpacing()) or \
       not np.allclose(pred_itk.GetOrigin(), ref_itk.GetOrigin()):
        print("Predicted dose grid differs from reference. Resampling predicted dose...")
        pred_itk = resample_image(pred_itk, ref_itk)
    
    # Resample CT to ref dose grid
    ct_arr = None
    if ct_itk:
        print("Resampling CT to reference dose grid...")
        ct_itk_resampled = resample_image(ct_itk, ref_itk)
        ct_arr = sitk.GetArrayFromImage(ct_itk_resampled)
        print(f"Resampled CT Array Shape: {ct_arr.shape}, Range: [{ct_arr.min():.1f}, {ct_arr.max():.1f}]")
        if np.abs(ct_arr).max() < 1e-3:
             print("Warning: Resampled CT is empty! Check spatial overlap.")
    
    dose_arr = sitk.GetArrayFromImage(ref_itk)
    pred_arr = sitk.GetArrayFromImage(pred_itk)
    diff_arr = pred_arr - dose_arr
    
    # Get max dose for consistent scaling
    vmax = max(dose_arr.max(), pred_arr.max()) or 1.0
    
    # Setup plot in 2x2 layout
    fig, axes_grid = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes_grid.flatten()
    plt.subplots_adjust(bottom=0.1, hspace=0.25, wspace=0.2)
    
    # Show CT as background if available
    im_cts = []
    im_doses = []
    def show_slice(ax, arr, title, is_diff=False, ct_only=False):
        if ct_arr is not None:
            # Use typical CT window (HU: -1000 to 1000) for visibility
            im_ct = ax.imshow(ct_arr[0], cmap='gray', vmin=-1000, vmax=1000, interpolation='none')
            im_cts.append(im_ct)
        
        if ct_only:
            ax.set_title(title)
            return None

        if is_diff:
            diff_max = np.abs(diff_arr).max() or 1.0
            im = ax.imshow(arr[0], cmap='bwr', vmin=-diff_max, vmax=diff_max, alpha=0.6 if ct_arr is not None else 1.0)
        else:
            im = ax.imshow(arr[0], cmap='turbo', vmin=0, vmax=vmax, alpha=0.6 if ct_arr is not None else 1.0)
        
        im_doses.append(im)
        ax.set_title(title)
        return im

    show_slice(axes[0], None, "1. CT Anatomy", ct_only=True)
    im_ref = show_slice(axes[1], dose_arr, "2. Reference Dose")
    fig.colorbar(im_ref, ax=axes[1], label='Dose')
    im_pred = show_slice(axes[2], pred_arr, "3. Predicted Dose")
    fig.colorbar(im_pred, ax=axes[2], label='Dose')
    im_diff = show_slice(axes[3], diff_arr, "4. Difference (Pred - Ref)", is_diff=True)
    fig.colorbar(im_diff, ax=axes[3], label='Dose Diff')
    
    # Slider for slices
    ax_slice = plt.axes([0.2, 0.03, 0.6, 0.02])
    slice_slider = Slider(
        ax=ax_slice,
        label='Slice ',
        valmin=0,
        valmax=len(dose_arr) - 1,
        valinit=len(dose_arr) // 2,
        valstep=1,
    )
    
    def update(val):
        idx = int(slice_slider.val)
        # Update all dose layers
        for im, data in zip(im_doses, [dose_arr, pred_arr, diff_arr]):
            im.set_data(data[idx])
        # Update all CT layers
        for im_ct in im_cts:
            im_ct.set_data(ct_arr[idx])
        fig.canvas.draw_idle()
    
    slice_slider.on_changed(update)
    
    def on_scroll(event):
        if event.button == 'up':
            new_val = min(slice_slider.val + 1, slice_slider.valmax)
        elif event.button == 'down':
            new_val = max(slice_slider.val - 1, slice_slider.valmin)
        else:
            return
        slice_slider.set_val(new_val)

    fig.canvas.mpl_connect('scroll_event', on_scroll)
    
    # Initial update to center slice
    update(len(dose_arr) // 2)
    
    print("Close the plot window to exit. Use mouse scroll to change slices.")
    plt.show()

if __name__ == "__main__":
    main()
