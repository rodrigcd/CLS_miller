import os

def load_plot_config(use_latex=False):
    import matplotlib
    import matplotlib.pyplot as plt
    plt.style.use("default")
    if use_latex:
        matplotlib.rc('text', usetex=True)
    # Configure figure
    #     matplotlib.rc('font', **{'family': 'Helvetica'})
    # matplotlib.rcParams['figure.dpi'] = 1000

    TICK_SIZE = 2

    SMALL_SIZE = 8
    MEDIUM_SIZE = 12
    BIGGER_SIZE = 14

    plt.rc('font', size=SMALL_SIZE)  # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALL_SIZE)  # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
    plt.rc('xtick', direction='out')
    plt.rc('ytick', direction='out')
    plt.rc('xtick', top=False)
    plt.rc('ytick', right=False)
    plt.rc('axes', labelpad=5)
    plt.rc('axes.spines', right=False)
    plt.rc('axes.spines', top=False)
    plt.rc('patch', facecolor='None')
    plt.rc('axes', facecolor='None')
    plt.rc('axes', linewidth=1)
    plt.rc('ytick.major', size=TICK_SIZE)
    plt.rc('xtick.major', width=1)
    plt.rc('xtick.major', size=TICK_SIZE)
    plt.rc('ytick.major', width=1)

    plot_options = Options()
    plot_options.line_width = 2
    plot_options.scatter_size = 15

    cmap = matplotlib.colormaps['vanimo']
    plot_options.reward_color = cmap(0.1)
    plot_options.cost_color = cmap(0.9)

    plot_options.numerical_solution_color = cmap(0.25)
    plot_options.analytical_solution_color = cmap(0.5)
    plot_options.non_control_color = 'lightsteelblue'
    plot_options.analytical_colormap = 'Greys'

    plot_options.optimal_agent = cmap(0.5)
    plot_options.overeager_agent = cmap(0.2)
    plot_options.lazy_agent = cmap(0.8)
    plot_options.alpha = 0.6

    plot_options.figsize = (13, 5)


class Options(object):

    def __str__(self):
        return str(self.__dict__)


def check_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)

