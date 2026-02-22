def center_obj(input_path, output_path):
    vertices = []
    other_lines = []

    with open(input_path, 'r') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.strip().split()
                x, y, z = map(float, parts[1:4])
                vertices.append((x, y, z))
            else:
                other_lines.append(line)

    xs, ys, zs = zip(*vertices)
    center = (
        (max(xs) + min(xs)) / 2,
        (max(ys) + min(ys)) / 2,
        (max(zs) + min(zs)) / 2
    )

    centered_vertices = [
        (x - center[0], y - center[1], z - center[2]) for x, y, z in vertices
    ]
    with open(output_path, 'w') as f:
        for x, y, z in centered_vertices:
            f.write(f'v {x:.6f} {y:.6f} {z:.6f}\n')
        for line in other_lines:
            f.write(line)

input = '/Users/isabellawood/Downloads/ImageToStl/rounded15_closed.obj'
output = '/Users/isabellawood/Desktop/Research/CAD Files/rounded15_closedC.obj'

center_obj(input, output)
