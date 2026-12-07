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
import json

def hw5_0(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw5/hw5_0.slang')
    dither_shader = device.load_compute_shader(slang_device, 'hw5/hw5_0.slang', 'dither_pass')
    # clear_shader = device.load_compute_shader(slang_device, 'hw5/hw5_0.slang', 'clear_buffers')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)
    shadow_buffer = buffer.create_texture_2d(slang_device, args.width, args.height, num_channels=1)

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
        # clear_shader.kernel.dispatch(
        #     thread_count=[args.width, args.height, 1],
        #     command_encoder=command_encoder,
        #     shadow_buffer=shadow_buffer
        # )
        # command_encoder.global_barrier()
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            shadow_buffer=shadow_buffer,
            **bindings,
        )
        command_encoder.global_barrier()
        dither_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            shadow_buffer=shadow_buffer
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())
