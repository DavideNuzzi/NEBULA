import torch
import numpy as np
import matplotlib.lines as mlines
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def apply_custom_style(ax, fig, style='dark'):

    if style == 'default':
        rc_context = {}
        style_additional_params = {
            'colors': plt.rcParams['axes.prop_cycle'].by_key()['color'],
            'cmap': 'viridis',
            'floating_labels_facecolor': '#FFFFFF',
            'floating_labels_edgecolor': '#000000',
        }
    elif style == 'dark':

        # Change every possible exposed parameter
        ax.set_facecolor(('#191919'))
        fig.set_facecolor(('#191919'))
        if hasattr(ax.xaxis, '_axinfo'):
            ax.xaxis._axinfo["grid"].update(
                {"color": "#FFFFFF", "linewidth": 0.1})
            ax.yaxis._axinfo["grid"].update(
                {"color": "#FFFFFF", "linewidth": 0.1})
            ax.zaxis._axinfo["grid"].update(
                {"color": "#FFFFFF", "linewidth": 0.1})
            ax.xaxis.pane.set_alpha(0.05)
            ax.yaxis.pane.set_alpha(0.05)
            ax.zaxis.pane.set_alpha(0.05)
            ax.xaxis.line.set_color('#FFFFFF')
            ax.yaxis.line.set_color('#FFFFFF')
            ax.zaxis.line.set_color('#FFFFFF')
        else:
            ax.spines['left'].set_color("#727272")
            ax.spines['right'].set_color('#727272')
            ax.spines['bottom'].set_color('#727272')
            ax.spines['top'].set_color('#727272')

        ax.tick_params(axis='x', colors='#FFFFFF')
        ax.tick_params(axis='y', colors='#FFFFFF')
        if ax.name == '3d':
            ax.tick_params(axis='z', colors='#FFFFFF')
        ax.xaxis.label.set_color('#FFFFFF')
        ax.yaxis.label.set_color('#FFFFFF')
        if ax.name == '3d':
            ax.zaxis.label.set_color('#FFFFFF')
        ax.title.set_color('#FFFFFF')

        # Some parameters can't be modified without the object existing (like a legend)
        # So we need to provide them as rcParams for a rc_context
        rc_context = {
            'legend.labelcolor': 'white',
            'legend.facecolor': '#121212',
            'legend.edgecolor': 'white',
            'axes.edgecolor': '#727272',
            'axes.labelcolor': '#FFFFFF',
            'xtick.color': '#FFFFFF',
            'ytick.color': '#FFFFFF',
        }

        # Other params are not for matplotlib
        style_additional_params = {
            'colors': ["#3D9ED6", '#E24A33', '#FBC15E', '#8EBA42', '#988ED5', '#FFB5B8', "#B66213", '#777777'],
            'cmap': 'jet',
            'floating_labels_facecolor': '#000000',
            'floating_labels_edgecolor': '#FFFFFF',
        }
    else:
        raise ValueError(f'Style [{style}] not found.')

    return rc_context, style_additional_params


def get_contrasting_color(c):
    luminance = c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722

    if luminance > 0.179*2:
        return '#000000'
    else:
        return '#FFFFFF'


def rgb_to_hex(r, g, b):
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(hex_str):
    hex_str = hex_str.lstrip('#')
    return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))


def mix_hex_colors(c1, c2, fac=0.5):
    rgb1 = hex_to_rgb(c1)
    rgb2 = hex_to_rgb(c2)

    # Linear Interpolation (LERP) for each channel
    mixed = [round(rgb1[i] + (rgb2[i] - rgb1[i]) * fac) for i in range(3)]
    return rgb_to_hex(*mixed)


def plot_latent_trajectory(z_latent, label=None, ax=None, fig=None,
                           style='default', figsize=(8, 8), colors=None, cmap=None,
                           elev=30, azim=120,
                           markersize=0, marker_alpha=0.5,
                           linewidth=0.5, line_alpha=0.5,
                           label_name=None, legend_label_names=None,
                           labels_on_plot=False, show_legend=True, legend_loc='best', legend_anchor=None,
                           axis_labels=['Latent Dim 1',
                                        'Latent Dim 2', 'Latent Dim 3']
                           ):

    # Create a figure if necessary
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(projection='3d', elev=elev, azim=azim)

    rc_context, style_additional_params = apply_custom_style(ax, fig, style)
    colors = colors or style_additional_params['colors']
    cmap = cmap or style_additional_params['cmap']

    # Make sure that the data is on the cpu and has the right shape
    if isinstance(z_latent, torch.Tensor):
        z_latent = z_latent.detach().cpu().numpy()
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()

    if z_latent.ndim > 2:
        z_latent = z_latent.squeeze()
    if label is not None and label.ndim > 1:
        label = label.squeeze()
    if label is None:
        label = np.zeros(z_latent.shape[0], dtype=np.int32)

    if z_latent.shape[-1] > 3:
        raise ValueError('Only z_latent with 3 dimensions is supported.')

    if np.issubdtype(label[0].dtype, np.integer):
        label_type = 'discrete'
    elif np.issubdtype(label[0].dtype, np.floating):
        label_type = 'continuous'
    else:
        raise ValueError('Label type not recognized.')

    # Handle the various labels cases in an unified way
    if label_type == 'discrete':
        changed_label_inds = list(np.where(label[1:] != label[:-1])[0])
        changed_label_inds.append(len(label) - 1)
    elif label_type == 'continuous':
        changed_label_inds = [len(label) - 1]

    with plt.rc_context(rc=rc_context):

        # Start plotting the various segments
        prev_ind = 0

        for ind in changed_label_inds:

            l = label[ind]
            x = z_latent[prev_ind:ind+1, :]

            # Markers
            if marker_alpha > 0:
                if label_type == 'discrete':
                    ax.plot(
                        *x.T, '.', color=colors[l], markersize=markersize, alpha=marker_alpha)
                elif label_type == 'continuous':
                    if isinstance(markersize, tuple):
                        ms = (label - label.min())/(label.max() - label.min()
                                                    ) * (markersize[1] - markersize[0]) + markersize[0]
                    else:
                        ms = markersize
                    ax.scatter(*x.T, s=ms, c=label,
                               alpha=marker_alpha, cmap=cmap)
            # Lines
            if line_alpha > 0:
                if label_type == 'discrete':
                    ax.plot(*x.T, '-', lw=linewidth,
                            color=colors[l], alpha=line_alpha)

                    # Lines merging different segments
                    if ind < z_latent.shape[0] - 2:
                        ax.plot([z_latent[ind+1, 0], z_latent[ind+2, 0]],
                                [z_latent[ind+1, 1], z_latent[ind+2, 1]],
                                [z_latent[ind+1, 2], z_latent[ind+2, 2]],
                                lw=linewidth, color=colors[l], alpha=line_alpha)
                elif label_type == 'continuous':

                    points = z_latent.reshape(-1, 1, 3)
                    segments = np.concatenate(
                        [points[:-1], points[1:]], axis=1)

                    segment_colors = label[:-1]

                    lc = Line3DCollection(segments, cmap=cmap, norm=Normalize(vmin=np.min(label), vmax=np.max(label)),
                                          linewidth=linewidth, alpha=line_alpha
                                          )

                    lc.set_array(segment_colors)
                    ax.add_collection(lc)

            prev_ind = ind

        # Axis
        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        ax.set_zlabel(axis_labels[2])

        # Floating labels
        if label_type == 'discrete' and labels_on_plot and legend_label_names is not None:
            unique_labels = np.unique(label)

            for label_id in unique_labels:
                points_for_label = z_latent[label == label_id, :]

                # Calculate the centroid (average position) of these points
                if points_for_label.size > 0:
                    centroid = points_for_label.mean(axis=0)

                    # Add a text annotation at the centroid
                    ax.text(
                        centroid[0], centroid[1], centroid[2],
                        s=legend_label_names[label_id],
                        color=colors[label_id],
                        fontsize=9,
                        bbox=dict(facecolor=style_additional_params['floating_labels_facecolor'], alpha=0.8,
                                  edgecolor=style_additional_params['floating_labels_edgecolor'], pad=3)
                    )

        # Show colorbar
        if label_type == 'continuous':
            norm = Normalize(vmin=np.min(label), vmax=np.max(label))
            sm = ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array(label)
            fig.colorbar(sm, ax=ax, shrink=0.3, aspect=8,
                         label=label_name, orientation='vertical')

        # Show legend
        if label_type == 'discrete' and not labels_on_plot and show_legend:

            unique_labels = np.unique(label)
            legend_handles = []
            legend_labels = []

            if legend_label_names is None:
                label_map = {l: str(l) for l in unique_labels}
            else:
                label_map = {
                    k: v for k, v in legend_label_names.items() if k in unique_labels}

            for l_val in unique_labels:
                line_color = colors[l_val % len(colors)]

                proxy_handle = mlines.Line2D(
                    [], [],
                    color=line_color, linestyle='-',
                    linewidth=linewidth * 2, marker='.',
                    markersize=markersize * 2,
                    markerfacecolor=line_color,
                    markeredgecolor=line_color,
                    alpha=1.0
                )

                legend_handles.append(proxy_handle)
                legend_labels.append(label_map.get(l_val, str(l_val)))

            if legend_anchor is None:
                ax.legend(handles=legend_handles, labels=legend_labels,
                          loc=legend_loc, title=label_name, frameon=True)
            else:
                ax.legend(handles=legend_handles, labels=legend_labels, loc=legend_loc,
                          title=label_name, frameon=True, bbox_to_anchor=legend_anchor)

    return fig, ax
