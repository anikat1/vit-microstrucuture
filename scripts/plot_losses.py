import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

if len(sys.argv) != 3:
    print("Usage: python plot_losses.py <csv_filename> <output_filename>")
    sys.exit(1)

main_dir = '/lustre/orion/world-shared/lrn075/anikat/vit-material/'
filename = sys.argv[1]
csv_path = os.path.join('/lustre/orion/world-shared/lrn075/anikat/checkpoints/crystal-unetr', filename)
output_filename = sys.argv[2]
if not os.path.exists(csv_path):
    print(f"File {csv_path} does not exist")
    sys.exit(1)

df = pd.read_csv(csv_path)

# Plot train_loss and val_loss
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(df['epoch'], df['train_loss'], label='Train Loss')
#plt.plot(df['epoch'], df['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
#plt.yscale('log')
plt.title('Train and Validation Loss')
plt.legend()

# Plot epoch_time
plt.subplot(1, 2, 2)
plt.plot(df['epoch'], df['epoch_time'], label='Epoch Time')
plt.xlabel('Epoch')
plt.ylabel('Time (s)')
#plt.yscale('log')
plt.title('Epoch Time')
plt.legend()

plt.tight_layout()
plt.savefig(f"{main_dir}/plots/{output_filename}.png")

# Calculate averages
#avg_epoch_loss = df['train_loss'].mean()
avg_fwd = df['avg_fwd_time'].mean()
avg_bwd = df['avg_bwd_time'].mean()
avg_data = df['avg_data_time'].mean()
avg_epoch = df['epoch_time'].mean()

#print(f"Average Epoch Loss: {avg_epoch_loss}")
print(f"Average Forward Time: {avg_fwd}")
print(f"Average Backward Time: {avg_bwd}")
print(f"Average Data Loading Time: {avg_data}")
print(f"Average Epoch Time: {avg_epoch}({avg_epoch/60} mins)")
