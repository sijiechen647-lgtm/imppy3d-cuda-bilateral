"""
IMPPY3D 官方合成粉末 256^3 全流程基线 —— stage 03 替换为 CuPy shared-tile GPU 双边滤波。

在官方 examples/segment_3d_particles/segment_3D_powder_particles.py 的
每个主要阶段前后插入 time.perf_counter()，运算与参数保持官方原样。

输入数据使用共享路径 data/powder_particles_256/（官方 256 张 TIFF 的副本），
输出写到 outputs/cpu/run_full/。

用法（隔离 venv 的 python）：
    python outputs/cpu/baseline_full.py                       # 尽可能完整
    python outputs/cpu/baseline_full.py --skip-voxel-model     # 跳过体素 VTK（最耗内存）
    python outputs/cpu/baseline_full.py --skip-characterize    # 跳过颗粒表征
"""
import argparse
import csv
import json
import os
import platform
import time
import traceback
import sys
from importlib.metadata import version as pkg_version
from pathlib import Path

import cupy as cp
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bilateral_gpu import (GPUBackend, compute_range_lut, compute_color_lut,
                           W_SIZE, BINS, THRESH)
from skimage import measure as meas
from skimage import morphology as morph
from skimage import restoration as rest
from skimage import segmentation as seg
from skimage.util import img_as_float, img_as_ubyte

import imppy3d.import_export as imex
import imppy3d.cv_processing_wrappers as cwrap
import imppy3d.volume_image_processing as vol
import imppy3d.bounding_box as box
import imppy3d.vtk_api as vapi

WORKSPACE = Path(__file__).resolve().parents[1]
DATA = WORKSPACE / "data" / "powder_particles_256"
OUT = WORKSPACE / "outputs" / "gpu" / "run_full"
OUT.mkdir(parents=True, exist_ok=True)
TIMING = OUT / "full_timing_gpu.json"


class Timer:
    def __init__(self):
        self.t = {}
        self.order = []

    def run(self, name, fn):
        self.order.append(name)
        t0 = time.perf_counter()
        try:
            value = fn()
            self.t[name] = {"seconds": time.perf_counter() - t0, "status": "ok"}
            return value
        except Exception as e:
            self.t[name] = {"seconds": time.perf_counter() - t0,
                            "status": "failed", "error": f"{type(e).__name__}: {e}",
                            "traceback": traceback.format_exc()}
            raise

    def mark(self, name, seconds):
        self.order.append(name)
        self.t[name] = {"seconds": seconds, "status": "ok"}


def bbox_search(timer, imgs_in, search_flag_in):
    """官方脚本内的 bbox_search 辅助函数（原样搬迁）。"""
    img_bound = seg.find_boundaries(imgs_in, connectivity=1,
                                    mode='inner', background=0)
    img_bound = img_as_ubyte(img_bound)
    bound_coords = np.argwhere(img_bound)
    bound_coords_xyz = vol.intrinsic_to_spatial(bound_coords)
    bbox_fit = box.min_bounding_box(bound_coords_xyz, search=search_flag_in)
    b_x = np.hstack((np.array(bbox_fit.x_len), bbox_fit.calc_x_vec()))
    b_y = np.hstack((np.array(bbox_fit.y_len), bbox_fit.calc_y_vec()))
    b_z = np.hstack((np.array(bbox_fit.z_len), bbox_fit.calc_z_vec()))
    b_irc = np.row_stack((b_x, b_y, b_z))
    b_irc[:, 1:4] = vol.spatial_to_intrinsic(b_irc[:, 1:4])
    ind = np.argsort(b_irc[:, 0])
    b_irc = b_irc[ind]
    bbox_center = vol.spatial_to_intrinsic(bbox_fit.center)
    return bbox_fit, b_irc, bbox_center


def convert_2d_list_to_str(list_in):
    return [[str(v) for v in row] for row in list_in]


def save_particle_props(list_in, path_in, header_in):
    with open(path_in, 'w', newline='') as f:
        w = csv.writer(f, delimiter=',')
        w.writerow(header_in)
        for row in convert_2d_list_to_str(list_in):
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-voxel-model", action="store_true")
    ap.add_argument("--skip-characterize", action="store_true")
    args = ap.parse_args()

    timer = Timer()
    meta = {
        "status": "running",
        "script": "outputs/gpu/baseline_full_gpu.py",
        "source": "github.com/usnistgov/imppy3d "
                  "examples/segment_3d_particles/segment_3D_powder_particles.py",
        "input_dir": str(DATA),
        "output_dir": str(OUT),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "cpu_count_logical": os.cpu_count(),
            "numpy": np.__version__,
            "skimage": __import__("skimage").__version__,
            "imppy3d": pkg_version("imppy3d"),
        },
    }

    try:
        # -------- IMPORT IMAGE SEQUENCE --------
        def load():
            imgs, names = imex.load_image_seq(str(DATA), file_name_in="powder",
                                              indices_in=(256,), flipz=True)
            if imgs is None:
                raise RuntimeError("load_image_seq 返回 None")
            return imgs, names
        imgs, imgs_names = timer.run("01_load_image_seq", load)
        num_imgs, num_rows, num_cols = imgs.shape
        meta["volume"] = {"shape": [num_imgs, num_rows, num_cols],
                          "dtype": str(imgs.dtype), "num_images": len(imgs_names)}

        # -------- NORMALIZE HISTOGRAM --------
        def normalize():
            x = imgs.reshape((num_imgs * num_rows, num_cols))
            x = cwrap.normalize_histogram(x, quiet_in=True)
            return x.reshape((num_imgs, num_rows, num_cols))
        imgs = timer.run("02_normalize_histogram", normalize)

        # -------- DENOISE + THRESHOLD (官方逐切片 for 循环) --------
        def denoise_threshold():
            # GPU 版本：与 skimage 0.20 逐位对齐的 shared-tile 双边滤波 + 阈值
            arr = np.ascontiguousarray(img_as_float(imgs))
            mx = np.array([arr[m].max() for m in range(num_imgs)], dtype=np.float64)
            color_luts = np.stack([compute_color_lut(mx[m]) for m in range(num_imgs)])
            range_lut = compute_range_lut()
            backend = GPUBackend()
            d_out, per_slice = backend.per_slice_bilateral(
                arr, mx, color_luts, range_lut, "shared")
            out = cp.asnumpy(backend.threshold_volume(d_out))
            meta["gpu"] = {"name": backend.name, "properties": backend.info(),
                           "variant": "shared"}
            return out, per_slice
        imgs, per_slice = timer.run("03_bilateral_threshold_loop", denoise_threshold)
        arr_ps = np.asarray(per_slice)
        meta["denoise_loop"] = {
            "params": {"win_size": 12, "sigma_color": 0.1,
                       "sigma_spatial": 16, "threshold": 100},
            "per_slice": {"first": float(arr_ps[0]), "last": float(arr_ps[-1]),
                          "mean": float(arr_ps.mean()), "median": float(np.median(arr_ps)),
                          "min": float(arr_ps.min()), "max": float(arr_ps.max()),
                          "all": [float(x) for x in per_slice]},
        }
        # 与独立核心基线逐字节交叉验证（同一阈值输出）
        np.save(OUT / "binary_after_threshold.npy", imgs)
        core_npy = WORKSPACE / "outputs" / "cpu" / "binary_core_flipz.npy"
        if core_npy.exists():
            meta["cross_check_with_core_baseline"] = bool(
                np.array_equal(np.load(core_npy), imgs))

        # -------- REFERENCE IMAGE --------
        ref_path = DATA / "powder_0127.tif"
        img_ref, _props = timer.run("04_load_reference",
                                    lambda: imex.load_image(str(ref_path), quiet_in=True))

        # -------- DELETE CLIPPED PARTICLES --------
        def del_edge():
            arr, n = vol.del_edge_particles_3D(imgs, img_ref)
            return arr, n
        imgs, n_edge = timer.run("05_del_edge_particles_3D", del_edge)
        meta["n_circular_edge_particles_erased"] = int(n_edge)

        def del_interfaces():
            arr = imgs
            count = 0
            for m in [0, num_imgs - 1]:
                label_arr = meas.label(arr[m], connectivity=2)
                for feat in meas.regionprops(label_arr):
                    seed_2d = tuple(feat.coords[0])
                    seed_3d = (m, seed_2d[0], seed_2d[1])
                    arr = morph.flood_fill(arr, seed_3d, 0, connectivity=2)
                    count += 1
            return arr, count
        imgs, n_iface = timer.run("06_del_interface_particles", del_interfaces)
        meta["n_interface_particles_erased"] = int(n_iface)

        # -------- REMOVE TINY PARTICLES --------
        def remove_small():
            min_feat_vol = 3 * 3 * 3
            lab = meas.label(imgs, connectivity=2)
            out = morph.remove_small_objects(lab, min_size=min_feat_vol, connectivity=2)
            out[np.nonzero(out)] = 255
            return img_as_ubyte(out)
        imgs = timer.run("07_remove_small_objects", remove_small)
        meta["binary_after_cleanup"] = {
            "nonzero_voxels": int(np.count_nonzero(imgs)),
            "unique_values": np.unique(imgs).tolist(),
        }

        # -------- SAVE BINARY IMAGE SEQUENCE --------
        # 注意: imppy3d.save_image_seq 不会创建目录, 且保存失败时只打印不抛异常
        def save_binary():
            binary_dir = OUT / "binary_imgs"
            binary_dir.mkdir(parents=True, exist_ok=True)
            imex.save_image_seq(imgs, str(binary_dir), "powder_binary_final.tif")
            n_saved = len(list(binary_dir.glob("*.tif")))
            assert n_saved == num_imgs, f"期望写出 {num_imgs} 张, 实际 {n_saved}"
            return n_saved
        meta["saved_binary_slices"] = timer.run("08_save_binary_sequence", save_binary)

        # -------- VOXEL MODEL --------
        voxel_size = 2.0
        if args.skip_voxel_model:
            timer.mark("09_voxel_model_vtk", 0.0)
            meta["09_voxel_model_vtk"] = {"status": "skipped_by_flag"}
        else:
            def voxel_model():
                vtk_obj = vapi.make_vtk_unstruct_grid(imgs, scale_spacing=voxel_size)
                vtk_obj.save(str(OUT / "particles_all_voxel.vtk"))
                return True
            try:
                timer.run("09_voxel_model_vtk", voxel_model)
            except Exception as e:
                meta["09_voxel_model_vtk"] = {"status": "failed",
                                              "error": f"{type(e).__name__}: {e}"}

        # -------- CHARACTERIZE PARTICLES --------
        part_props, vtk_part_list = [], []
        if args.skip_characterize:
            timer.mark("10_label_regionprops", 0.0)
            timer.mark("11_particle_characterization", 0.0)
            meta["characterization"] = {"status": "skipped_by_flag"}
        else:
            label_arr = timer.run("10_label_regionprops",
                                  lambda: meas.label(imgs, connectivity=1))
            feat_props = timer.run("10b_regionprops",
                                   lambda: meas.regionprops(label_arr))
            num_feats = len(feat_props)
            meta["num_particles"] = int(num_feats)

            def characterize():
                min_feat_size = 6 ** 3
                props, meshes = [], []
                for idx, cur in enumerate(feat_props):
                    particle_id = idx + 1
                    cur_img = img_as_ubyte(cur.image)
                    cur_fill = img_as_ubyte(cur.filled_image)
                    cent = cur.centroid
                    cent = (np.round(cent[0]).astype(np.int32),
                            np.round(cent[1]).astype(np.int32),
                            np.round(cent[2]).astype(np.int32))
                    n_solid = np.count_nonzero(cur_img)
                    n_filled = np.count_nonzero(cur_fill)
                    v3 = voxel_size ** 3
                    solid_vol, filled_vol = n_solid * v3, n_filled * v3
                    void_vol = filled_vol - solid_vol
                    eqv_diam = 2.0 * np.cbrt(0.23873241463 * filled_vol)
                    trans_irc = np.array([cur.bbox[0], cur.bbox[1], cur.bbox[2]])
                    trans_xyz = voxel_size * vol.intrinsic_to_spatial(trans_irc)

                    if n_filled >= min_feat_size:
                        verts, faces, normals, vals = vapi.convert_voxels_to_surface(
                            cur_fill, iso_level=125, scale_spacing=voxel_size)
                        surf = vapi.make_vtk_surf_mesh(verts, faces, vals, smth_iter=5)
                        surf_area = surf.area
                        surf_vol = surf.volume
                        sphericity = 1.46459188756 * np.cbrt((6.0 * surf_vol) ** 2) / surf_area
                        _b, lwt, b_cent = bbox_search(timer, cur_img, 4)
                        b_l, b_w, b_t = voxel_size * lwt[2, 0], voxel_size * lwt[1, 0], voxel_size * lwt[0, 0]
                        b_lv = np.array([lwt[2, 1], lwt[2, 2], lwt[2, 3]])
                        b_wv = np.array([lwt[1, 1], lwt[1, 2], lwt[1, 3]])
                        b_tv = np.array([lwt[0, 1], lwt[0, 2], lwt[0, 3]])
                        surf.translate(tuple(trans_xyz), inplace=True)
                        b_cent = b_cent + trans_irc
                        b_cent = b_cent * voxel_size
                        surf.point_data['Particle ID'] = particle_id * np.ones(
                            surf.n_points, dtype=np.int32)
                        meshes.append(surf)
                    else:
                        sphericity = -1
                        b_cent = np.array([-1, -1, -1])
                        b_l = b_w = b_t = -1
                        b_lv = b_wv = b_tv = np.array([-1, -1, -1])

                    props.append([
                        particle_id, voxel_size, solid_vol, void_vol, eqv_diam,
                        sphericity, b_cent[0], b_cent[1], b_cent[2],
                        b_l, b_w, b_t, b_l / b_w, b_l / b_t, b_w / b_t,
                        b_lv[0], b_lv[1], b_lv[2], b_wv[0], b_wv[1], b_wv[2],
                        b_tv[0], b_tv[1], b_tv[2],
                    ])
                return props, meshes
            try:
                part_props, vtk_part_list = timer.run("11_particle_characterization", characterize)
                meta["n_characterized_meshes"] = len(vtk_part_list)

                header = ['Particle ID', 'Voxel Edge Length (um)', 'Solid Volume (um^3)',
                          'Void Volume (um^3)', 'Equiv. Spher. Diameter (um)',
                          'Approx. Sphericity', 'BBox Center Rev-Img Pos. [um]',
                          'BBox Center Row Pos. [um]', 'BBox Center Col Pos. [um]',
                          'BBox (L)ength [um]', 'BBox (W)idth [um]', 'BBox (T)hickness [um]',
                          'BBox L/W', 'BBox L/T', 'BBox W/T',
                          'L_Vec. Rev-Img Index', 'L_Vec. Row Index', 'L_Vec. Col Index',
                          'W_Vec. Rev-Img Index', 'W_Vec. Row Index', 'W_Vec. Col Index',
                          'T_Vec. Rev-Img Index', 'T_Vec. Row Index', 'T_Vec. Col Index']
                timer.run("12_save_particle_csv", lambda: save_particle_props(
                    part_props, str(OUT / "particle_shape_properties.csv"), header))

                def merge():
                    if not vtk_part_list:
                        return False
                    merged = vtk_part_list[0]
                    for i in np.arange(1, len(vtk_part_list)):
                        merged.merge(vtk_part_list[i], merge_points=False, inplace=True)
                    merged.save(str(OUT / "particles_analyzed_surf.vtk"))
                    return True
                timer.run("13_merge_surface_vtk", merge)
            except Exception as e:
                meta["characterization"] = {"status": "failed",
                                            "error": f"{type(e).__name__}: {e}"}

        meta["status"] = "success"
    except Exception as e:
        meta["status"] = "failed"
        meta["fatal_error"] = f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc()

    meta["timing"] = timer.t
    meta["timing_order"] = timer.order
    meta["total_seconds"] = sum(v.get("seconds", 0.0) for v in timer.t.values())
    with open(TIMING, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items()
                      if k not in ("timing", "traceback")}, indent=2, ensure_ascii=False))
    print("\n=== TIMING ===")
    for name in timer.order:
        info = timer.t[name]
        print(f"{name:35s} {info['seconds']:9.4f} s  [{info['status']}]")


if __name__ == "__main__":
    main()
