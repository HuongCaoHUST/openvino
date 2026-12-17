project('gst-yolov8', 'cpp', version : '0.1.0', license : 'LGPL',
  default_options : ['cpp_std=c++17'])

plugins_install_dir = join_paths(get_option('libdir'), 'gstreamer-1.0')

gst_version = meson.project_version()
api_version = '1.0'

gst_dep = dependency('gstreamer-1.0', version : '>=1.18', required : true)
gstbase_dep = dependency('gstreamer-base-1.0', version : '>=1.18', required : true)
gstvideo_dep = dependency('gstreamer-video-1.0', version : '>=1.18', required : true)
openvino_dep = dependency('OpenVINO', method : 'cmake', modules : ['openvino::runtime'], required : true)
opencv_dep = dependency('opencv4', required : true)
thread_dep = dependency('threads', required : true)

subdir('src')
