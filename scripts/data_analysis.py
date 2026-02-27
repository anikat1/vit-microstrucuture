import tifffile, numpy as np
import matplotlib.pyplot as plt

dir = '/lustre/orion/world-shared/lrn075/anikat/dataset/nCT/'
recon_fn = 'REC_nCT_2hr.tiff'
seg_fn = 'mask_3D_ZYX_nCT_2hr.tiff'

# read the volumes
recon = tifffile.imread(dir+recon_fn)
seg = tifffile.imread(dir+seg_fn).astype('float16')

# Check dataset sizes and shapes
print("Reconstruction file shape:", recon.shape)
print("Reconstruction file dtype:", recon.dtype)
print("Reconstruction volume size (total voxels):", recon.size)
print("Reconstruction dimensions: Depth =", recon.shape[0], ", Height =", recon.shape[1], ", Width =", recon.shape[2])

print("\nSegmentation file shape:", seg.shape)
print("Segmentation file dtype:", seg.dtype)
print("Segmentation volume size (total voxels):", seg.size)
print("Segmentation dimensions: Depth =", seg.shape[0], ", Height =", seg.shape[1], ", Width =", seg.shape[2])

# Check number of integer labels/classes in segmentation
unique_labels = np.unique(seg)
print("\nUnique labels in segmentation:", unique_labels)
print("Number of classes/labels:", len(unique_labels))

# define display windows
recon_disp = [1.139E-3 - 1.696E-3/2,    1.139E-3 + 1.696E-3/2]
seg_disp = [0,4]
'''
# Plot axial slice
plt.figure()
plt.subplot(1,2,1); plt.imshow(recon[recon.shape[0]//2], vmin=recon_disp[0], vmax=recon_disp[1], cmap='gray')
plt.subplot(1,2,2); plt.imshow(seg[seg.shape[0]//2], vmin=seg_disp[0], vmax=seg_disp[1], cmap='magma')

# Plot sagittal slice
plt.figure()
plt.subplot(1,2,1); plt.imshow(np.squeeze(recon[:,recon.shape[1]//2,:]), vmin=recon_disp[0], vmax=recon_disp[1], cmap='gray')
plt.subplot(1,2,2); plt.imshow(np.squeeze(seg[:,seg.shape[1]//2,:]), vmin=seg_disp[0], vmax=seg_disp[1], cmap='magma')

# Plot coronal slice
plt.figure()
plt.subplot(1,2,1); plt.imshow(np.squeeze(recon[:,:,recon.shape[2]//2]), vmin=recon_disp[0], vmax=recon_disp[1], cmap='gray')
plt.subplot(1,2,2); plt.imshow(np.squeeze(seg[:,:,seg.shape[2]//2]), vmin=seg_disp[0], vmax=seg_disp[1], cmap='magma')

plt.savefig('data_visualization.png', dpi=300)
'''