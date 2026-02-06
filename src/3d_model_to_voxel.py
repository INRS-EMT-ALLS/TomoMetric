import time

import napari
import numpy as np
import trimesh


def get_coords(x_max, y_max, z_max):
    x_list = np.arange(0, x_max + 1, 1, dtype=np.float64)
    y_list = np.arange(0, y_max + 1, 1 / (x_max + 1), dtype=np.float64)
    y_list = np.floor(y_list)
    x_list = np.tile(x_list, y_max + 1)
    xy_list = np.vstack((x_list, y_list))
    z_list = np.arange(0, z_max + 1, 1 / xy_list.shape[1], dtype=np.float64)
    z_list = np.floor(z_list)
    xy_list = np.tile(xy_list, z_max + 1)
    z_list = z_list[: xy_list.shape[1]]
    xyz_list = np.vstack((xy_list, z_list)).T
    return xyz_list

def voxelize(file,scale):
    mesh = trimesh.load_mesh(file)
    bounds = np.array(mesh.bounds)
    translation_matrix = np.array(
        [
            [1, 0, 0, -bounds[0, 0]],
            [0, 1, 0, -bounds[0, 1]],
            [0, 0, 1, -bounds[0, 2]],
            [0, 0, 0, 1],
        ]
    )


    make_smaller = np.array([[scale, 0, 0, 0], [0, scale, 0, 0], [0, 0, scale, 0], [0, 0, 0, 1]])
    mesh.apply_transform(translation_matrix)
    mesh.apply_transform(make_smaller)
    mesh.fill_holes()
    i_max, j_max, k_max = np.ceil(mesh.bounds[1])
    i_max = int(i_max)
    j_max = int(j_max)
    k_max = int(k_max)
    voxel_array = np.zeros([i_max + 1, j_max + 1, k_max + 1])
    startTime = time.time()
    coords = get_coords(i_max, j_max, k_max)
    contains = np.array([mesh.contains(coords)]).T
    print("Time elapsed:" + str(time.time() - startTime))
    valid_coordinates = coords * contains
    rows_summed = np.sum(valid_coordinates, axis=1)
    valid_coordinates = np.delete(
        valid_coordinates, np.where(rows_summed == 0), axis=0
    ).astype(np.int32)

    ## Only use of AI is this line. Thanks DeepWiki
    voxel_array[
        valid_coordinates[:, 0], valid_coordinates[:, 1], valid_coordinates[:, 2]
    ] = 1
    ##

    return voxel_array

result = voxelize("ModelNet40/person/test/person_0103.off",1)

viewer, image_layer = napari.imshow(result)
napari.run()
