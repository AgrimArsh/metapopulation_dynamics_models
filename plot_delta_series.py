import csv
import os
import matplotlib.pyplot as plt

CSV_PATH = os.path.join(os.path.dirname(__file__), 'mean permanent extinction time.csv')
OUT_PNG = os.path.join(os.path.dirname(__file__), 'docs', 'delta_extinction_plot.png')

def read_csv(path):
    deltas = []
    series = { 'CHL_Flask1': [], 'CHL_Flask2': [], 'BRA_Flask1': [], 'BRA_Flask2': [] }
    with open(path, newline='') as fh:
        reader = csv.reader(fh)
        # skip comment header lines
        for row in reader:
            if not row:
                continue
            if row[0].lstrip().startswith('#'):
                continue
            # header row
            if row[0].strip().lower() == 'delta':
                headers = [c.strip() for c in row]
                continue
            # data row
            vals = [c.strip() for c in row]
            deltas.append(float(vals[0]))
            series['CHL_Flask1'].append(float(vals[1]))
            series['CHL_Flask2'].append(float(vals[2]))
            series['BRA_Flask1'].append(float(vals[3]))
            series['BRA_Flask2'].append(float(vals[4]))
    return deltas, series


def plot(deltas, series, out_png=OUT_PNG):
    plt.figure(figsize=(8,5))
    plt.plot(deltas, series['CHL_Flask1'], marker='o', label='CHL Flask1')
    plt.plot(deltas, series['CHL_Flask2'], marker='s', label='CHL Flask2')
    plt.plot(deltas, series['BRA_Flask1'], marker='^', label='BRA Flask1')
    plt.plot(deltas, series['BRA_Flask2'], marker='d', label='BRA Flask2')
    plt.xlabel('Delta')
    plt.ylabel('Mean permanent extinction time')
    plt.title('Extinction time vs Delta')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    print(f'Saved plot to: {out_png}')


if __name__ == '__main__':
    deltas, series = read_csv(CSV_PATH)
    plot(deltas, series)
