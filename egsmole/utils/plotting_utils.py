# import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np

# # Function to visualize orbitals using Plotly
# def visualize_orbital(mol, mo_coeff, grid_points=50, x_lim=(-5,5), y_lim=(-5,5), z_lim=(-5,5)):
#     # Define grid
#     X, Y, Z = np.meshgrid(np.linspace(x_lim[0], x_lim[1], grid_points),
#                          np.linspace(y_lim[0], y_lim[1], grid_points),
#                          np.linspace(z_lim[0], z_lim[1], grid_points))
#     coords = np.vstack((X.flatten(), Y.flatten(), Z.flatten())).T

#     # Evaluate orbitals on the grid
#     ao_values = mol.eval_gto('GTOval', coords)
#     orbital_values = np.dot(ao_values, mo_coeff).reshape((grid_points, grid_points, grid_points))
#     orbital_values[np.abs(orbital_values) < 0.1 * np.max(np.abs(orbital_values))] = 0

#     # Create a 3D surface plot using Plotly
#     fig = go.Figure(data=go.Volume(
#         x=X.flatten(),
#         y=Y.flatten(),
#         z=Z.flatten(),
#         value=orbital_values.flatten(),
#         isomin=np.min(orbital_values),
#         isomax=np.max(orbital_values),
#         opacity=0.1,  # Adjust opacity
#         surface_count=10,  # Number of isosurfaces
#     ))

#     # Add atom cores to the plot
#     atom_coords = mol.atom_coords()
#     atom_symbols = [atom[0] for atom in mol._atom]
#     for i, (x, y, z) in enumerate(atom_coords):
#         fig.add_trace(go.Scatter3d(
#             x=[x],
#             y=[y],
#             z=[z],
#             mode='markers+text',
#             marker=dict(size=5, color='red'),
#             text=[atom_symbols[i]],
#             textposition='top center'
#         ))

#     # Adjust camera view
#     fig.update_layout(scene=dict(
#         aspectmode='cube',
#         camera=dict(
#             eye=dict(x=-1.5, y=0.5, z=0.5),  # Adjust the camera position
#         )
#     ))

#     fig.show()


def plot_embeddings(embeddings, range=None, title=None):
    if range is not None:
        [vmax, vmin] = range
        plt.imshow(embeddings, cmap="coolwarm", vmin=vmin, vmax=vmax, aspect="auto")
    else:
        plt.imshow(embeddings, cmap="coolwarm", aspect="auto")

    if title is not None:
        plt.title(title)

    plt.colorbar()
    plt.show()


def plot_two_embeddings(embeddings1, embeddings2, range=None, title1=None, title2=None):
    fig, axes = plt.subplots(
        1, 2, figsize=(18, 6)
    )  # Create a figure with 1 row and 2 columns

    # Plot the first embedding
    if range is not None:
        [vmax, vmin] = range
        im1 = axes[0].imshow(
            embeddings1.cpu().numpy(),
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )
    else:
        im1 = axes[0].imshow(embeddings1.cpu().numpy(), cmap="coolwarm", aspect="auto")

    if title1 is not None:
        axes[0].set_title(title1)

    fig.colorbar(im1, ax=axes[0])  # Add colorbar to the first plot

    # Plot the second embedding
    if range is not None:
        [vmax, vmin] = range
        im2 = axes[1].imshow(
            embeddings2.cpu().numpy(),
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )
    else:
        im2 = axes[1].imshow(embeddings2.cpu().numpy(), cmap="coolwarm", aspect="auto")

    if title2 is not None:
        axes[1].set_title(title2)

    fig.colorbar(im2, ax=axes[1])  # Add colorbar to the second plot

    plt.show()


def plot_t2_slices_with_ground_truth(batch, outputs, target):
    # Create a figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    n_oc, n_vi = batch["t1_ccsd"].shape[1], batch["t1_ccsd"].shape[2]

    # Visualization logic for t2_ccsd
    im1 = ax1.imshow(
        outputs[0][:n_oc, -1, :n_vi, -1].detach().cpu().numpy(),
        cmap="viridis",
    )
    ax1.set_title("Prediction")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Visualization logic for t2_ccsd
    im2 = ax2.imshow(
        target[0][:n_oc, -1, :n_vi, -1]
        .detach()
        .cpu()
        .numpy(),
        cmap="viridis",
    )
    ax2.set_title("Ground Truth")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # Adjust the layout
    plt.tight_layout()

    return fig

def plot_t2_distribution(outputs, target):
    # Create a figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    outputs_vector = outputs[0].abs().detach().cpu().numpy().flatten()
    # log_outputs_vector = np.log1p(np.abs(outputs_vector))
    
    target_vector = target[0].abs().detach().cpu().numpy().flatten()
    # log_target_vector = np.log1p(np.abs(target_vector))
    # bin them
    n = 4
    bins = np.logspace(-11, 0, 11*n+1)
    binned_outputs, _ = np.histogram(outputs_vector, bins=bins)
    binned_targets, _ = np.histogram(target_vector, bins=bins)

    widths = np.diff(bins) * 0.7  # Adjust widths for better visibility
    ax1.bar(bins[:-1], binned_targets, width=widths, alpha=0.5, label='Ground Truth', color='orange')
    ax1.bar(bins[:-1], binned_outputs, width=widths, alpha=0.5, label='Predicted', color='blue')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    
    ax1.set_title("T2 Distribution")
    ax1.set_xlabel("Log1p Absolute Value")
    ax1.set_ylabel("Density")
    ax1.legend()
    
    # now let's plot the difference:
    difference_vector = np.log1p(np.abs(outputs_vector) - np.abs(target_vector))
    binned_difference, _ = np.histogram(difference_vector, bins=bins)
    ax2.bar(bins[:-1], binned_difference, width=widths, color='green', alpha=0.7)
    ax2.set_title("Difference (Predicted - Ground Truth)")
    ax2.set_xlabel("Log1p Absolute Value")
    ax2.set_ylabel("Density Difference")
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.axhline(0, color='red', linestyle='--')  # Add a horizontal line at y=0
    # ax2.set_ylim(-0.01, 0.01)  # Set y-axis limits for better visibility
    
    # Adjust the layout
    plt.tight_layout()
    return fig