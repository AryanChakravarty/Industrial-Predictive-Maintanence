import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
import matplotlib.patches as patches
from pathlib import Path

fig, ax = plt.subplots(1, 1, figsize=(14, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Define colors
input_color = '#E3F2FD'
process_color = '#FFF3E0'
model_color = '#F3E5F5'
output_color = '#E8F5E9'
arrow_color = '#424242'

# Title
ax.text(5, 9.5, 'Predictive Maintenance System Architecture', 
        ha='center', va='top', fontsize=18, fontweight='bold')

# Layer 1: Data Input
ax.add_patch(FancyBboxPatch((0.5, 7.5), 2, 1, boxstyle="round,pad=0.1", 
                           facecolor=input_color, edgecolor='black', linewidth=1.5))
ax.text(1.5, 8, 'Data Input\nfactory_sensor_simulator\n500k rows', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Layer 2: Preprocessing
ax.add_patch(FancyBboxPatch((3.5, 7.5), 2, 1, boxstyle="round,pad=0.1", 
                           facecolor=process_color, edgecolor='black', linewidth=1.5))
ax.text(4.5, 8, 'Data Preprocessing\n- Imputation\n- Scaling\n- Encoding', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Layer 3: Feature Selection
ax.add_patch(FancyBboxPatch((6.5, 7.5), 2, 1, boxstyle="round,pad=0.1", 
                           facecolor=process_color, edgecolor='black', linewidth=1.5))
ax.text(7.5, 8, 'No-Leak Feature\nSelection\n(Remove future info)', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Layer 4: Training
ax.add_patch(FancyBboxPatch((1.5, 5.5), 2, 1, boxstyle="round,pad=0.1", 
                           facecolor=model_color, edgecolor='black', linewidth=1.5))
ax.text(2.5, 6, 'Model Training\n- LogReg (Primary)\n- DT, RF, SVC\n(Time-based split)', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Layer 5: Evaluation
ax.add_patch(FancyBboxPatch((4.5, 5.5), 2.5, 1, boxstyle="round,pad=0.1", 
                           facecolor=model_color, edgecolor='black', linewidth=1.5))
ax.text(5.75, 6, 'Evaluation\n- CM, ROC/PR\n- CV, SHAP\n- Metrics', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Layer 6: Threshold Optimization
ax.add_patch(FancyBboxPatch((7.5, 5.5), 2, 1, boxstyle="round,pad=0.1", 
                           facecolor=model_color, edgecolor='black', linewidth=1.5))
ax.text(8.5, 6, 'Threshold\nOptimization\n(Cost-sensitive)', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Layer 7: Inference
ax.add_patch(FancyBboxPatch((2.5, 3.5), 2, 1, boxstyle="round,pad=0.1", 
                           facecolor=output_color, edgecolor='black', linewidth=1.5))
ax.text(3.5, 4, 'Model Inference\nCLI: 03_infer.py\nApply thresholds', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Layer 8: Output
ax.add_patch(FancyBboxPatch((5.5, 3.5), 2.5, 1, boxstyle="round,pad=0.1", 
                           facecolor=output_color, edgecolor='black', linewidth=1.5))
ax.text(6.75, 4, 'Predictions Output\n- prediction\n- score\n- at_risk', 
        ha='center', va='center', fontsize=10, fontweight='bold')

# Arrows (Data Flow)
# Input to Preprocessing
arrow1 = FancyArrowPatch((2.5, 8), (3.5, 8), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow1)

# Preprocessing to Feature Selection
arrow2 = FancyArrowPatch((5.5, 8), (6.5, 8), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow2)

# Feature Selection to Training
arrow3 = FancyArrowPatch((7.5, 7.5), (2.5, 6), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow3)

# Training to Evaluation
arrow4 = FancyArrowPatch((3.5, 6), (4.5, 6), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow4)

# Evaluation to Threshold
arrow5 = FancyArrowPatch((7, 6), (7.5, 6), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow5)

# Training/Threshold to Inference
arrow6 = FancyArrowPatch((2.5, 5.5), (3.5, 4), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow6)

arrow7 = FancyArrowPatch((8.5, 5.5), (6.75, 4), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow7)

# Inference to Output
arrow8 = FancyArrowPatch((4.5, 4), (5.5, 4), arrowstyle='->', 
                        mutation_scale=20, linewidth=2, color=arrow_color)
ax.add_patch(arrow8)

# Side boxes for artifacts
ax.add_patch(FancyBboxPatch((0.2, 0.5), 2.3, 2, boxstyle="round,pad=0.1", 
                           facecolor='#FAFAFA', edgecolor='gray', linewidth=1, linestyle='--'))
ax.text(1.35, 2, 'Saved Artifacts:\n• Models (.joblib)\n• Metrics (JSON)\n• Plots (PNG)\n• Thresholds', 
        ha='center', va='center', fontsize=9, style='italic')

ax.add_patch(FancyBboxPatch((7.5, 0.5), 2.3, 2, boxstyle="round,pad=0.1", 
                           facecolor='#FAFAFA', edgecolor='gray', linewidth=1, linestyle='--'))
ax.text(8.65, 2, 'Quality Checks:\n• Data Quality\n• Leakage Audit\n• CV Validation', 
        ha='center', va='center', fontsize=9, style='italic')

OUTPUT_DIR = Path('results/visualizations')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.tight_layout()
plt.savefig(str(OUTPUT_DIR / 'architecture.png'), dpi=300, bbox_inches='tight')
print(f"[INFO] Architecture diagram saved => {OUTPUT_DIR / 'architecture.png'}")
plt.close()

