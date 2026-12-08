import slangpy as spy
import device
import buffer
import window
import math
import time
import statistics
import numpy as np
import image
from PIL import Image
import os
from . import hw5_scene
from . import record
import json

FRAME_DT = 1.0 / 60.0

def hw5_0(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw5/hw5_0.slang')
    dither_shader = device.load_compute_shader(slang_device, 'hw5/hw5_0.slang', 'dither_pass')
    clear_shader = device.load_compute_shader(slang_device, 'hw5/hw5_0.slang', 'clear_buffers')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)
    shadow_buffer = buffer.create_texture_2d(slang_device, args.width, args.height, num_channels=1)
    depth_buffer = buffer.create_texture_2d(slang_device, args.width, args.height, num_channels=1)
    normal_buffer = buffer.create_texture_2d(slang_device, args.width, args.height)
    border_map = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = hw5_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw5_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw5_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        clear_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            shadow_buffer=shadow_buffer,
            depth_buffer=depth_buffer,
            normal_buffer=normal_buffer,
            border_map=border_map
        )
        command_encoder.global_barrier()
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            shadow_buffer=shadow_buffer,
            depth_buffer=depth_buffer,
            normal_buffer=normal_buffer,
            border_map=border_map,
            **bindings,
        )
        command_encoder.global_barrier()
        dither_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            shadow_buffer=shadow_buffer,
            depth_buffer=depth_buffer,
            normal_buffer=normal_buffer,
            # border_color=bindings['border_color'],
            border_map=border_map
        )

    output = getattr(args, 'output', None)
    if output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        simulated_time = 0.0

        def step(command_encoder):
            nonlocal simulated_time
            update(simulated_time, bindings)
            simulated_time += FRAME_DT

        def draw(command_encoder):
            render(command_encoder, bindings, img)

        record.record_hw5(
            slang_device, img, step, draw, output,
            duration=getattr(args, 'duration', 5.0),
            fps=getattr(args, 'fps', 30),
            dt=FRAME_DT)
