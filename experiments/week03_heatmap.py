import numpy as np
import matplotlib.pyplot as plt

y, x = np.ogrid[:96, :128]   # 세로 96칸, 가로 128칸짜리 지도
cx, cy = 64, 48              # 중심: 가로 64, 세로 48
sigma = 16                # 밝기가 퍼지는 정도

heatmap = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))

cx2, cy2 = 96, 48
heatmap2 = np.exp(-((x - cx2)**2 + (y - cy2)**2) / (2 * sigma**2))
heatmap = np.maximum(heatmap, heatmap2)

plt.imshow(heatmap, cmap="hot")
plt.savefig(f"results/week03_heatmap_sigma{sigma}.png")
plt.show()