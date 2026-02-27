import pandas as pd
import tifffile, numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import precision_recall_fscore_support

dir = '/lustre/orion/world-shared/lrn075/anikat/checkpoints/crystal-unetr-1hr/'
dir_inference = dir + 'inference_crystal_64_2_3d_train_200_1hr/'
df = pd.read_csv(dir_inference+"inference_log.csv")

label_fn = "full_label_volume_updated_label.tiff"
pred_fn = "full_pred_volume_updated_label.tiff"

avg_inf_time = df["avg_inference_time"][1:].mean()
avg_loss = df["avg_loss"].mean()
print("Average inference time per volume (s):", avg_inf_time)
print("Average loss:", avg_loss)
avg_acc = df["avg_acc"].mean()   # NaN values are ignored by default
avg_acc1 = df["acc_c1"].mean()   # NaN values are ignored by default
avg_acc2 = df["acc_c2"].mean()   # NaN values are ignored by default
avg_acc3 = df["acc_c3"].mean()   # NaN values are ignored by default
avg_acc4 = df["acc_c4"].mean()   # NaN values are ignored by default

print("Average accuracy all, c1, c2, c3, c4(non-NaN only):", avg_acc, avg_acc1, avg_acc2, avg_acc3, avg_acc4)

pred = tifffile.imread(dir_inference+pred_fn)
label = tifffile.imread(dir_inference+label_fn).astype('float16')

print(f"Pred min: {np.min(pred)}, max: {np.max(pred)}")
print(f"Label min: {np.min(label)}, max: {np.max(label)}")

# Compute metrics
pred_flat = pred.flatten()
label_flat = label.flatten().astype(int)
precision, recall, f1, support = precision_recall_fscore_support(label_flat, pred_flat, average=None, labels=[0,1,2,3])
print("Per class - Precision:", precision)
print("Per class - Recall:", recall)
print("Per class - F1:", f1)
print("Support:", support)

# Mean
precision_mean, recall_mean, f1_mean, _ = precision_recall_fscore_support(label_flat, pred_flat, average='macro')
print(f"Mean Precision: {precision_mean}, Mean Recall: {recall_mean}, Mean F1: {f1_mean}")

pred_disp = [0, 3]  # For 4 classes (0-3)
label_disp = [0, 3]

slice_idx = 250 #np.random.randint(300, pred.shape[0])
colors = ['black', 'red', 'green', 'blue']
cmap = ListedColormap(colors)
# Plot axial slice
plt.figure()
plt.subplot(1,2,1); plt.imshow(pred[slice_idx], vmin=0, vmax=3, cmap=cmap)
plt.title('Predicted')
plt.axis('off')
plt.subplot(1,2,2); plt.imshow(label[slice_idx], vmin=0, vmax=3, cmap=cmap)
plt.title('Label')
plt.axis('off')
plt.savefig(dir_inference+f"inference_slices{slice_idx}_YX_updated.png", dpi=300)

# Plot sagittal slice
plt.figure()
plt.subplot(1,2,1); plt.imshow(np.squeeze(pred[:,slice_idx,:]), vmin=0, vmax=3, cmap=cmap)
plt.title('Predicted')
plt.axis('off')
plt.subplot(1,2,2); plt.imshow(np.squeeze(label[:,slice_idx,:]), vmin=0, vmax=3, cmap=cmap)
plt.title('Label')
plt.axis('off')
plt.savefig(dir_inference+f"inference_slices{slice_idx}_ZX_updated.png", dpi=300)
# Plot coronal slice
plt.figure()
plt.subplot(1,2,1); plt.imshow(np.squeeze(pred[:,:,slice_idx]), vmin=0, vmax=3, cmap=cmap)
plt.title('Predicted')
plt.axis('off')
plt.subplot(1,2,2); plt.imshow(np.squeeze(label[:,:,slice_idx]), vmin=0, vmax=3, cmap=cmap)
plt.title('Label')
plt.axis('off')
plt.savefig(dir_inference+f"inference_slices{slice_idx}_ZY_updated.png", dpi=300)
