plugin_c_args = ['-DHAVE_CONFIG_H']

cdata = configuration_data()
cdata.set_quoted('PACKAGE_VERSION', gst_version)
cdata.set_quoted('PACKAGE', 'gst-yolo26-plugin')
cdata.set_quoted('GST_LICENSE', 'LGPL')
cdata.set_quoted('GST_API_VERSION', api_version)
cdata.set_quoted('GST_PACKAGE_NAME', 'GStreamer YOLO26 OpenVINO Plug-ins')
cdata.set_quoted('GST_PACKAGE_ORIGIN', 'https://gstreamer.freedesktop.org')
configure_file(output : 'config.h', configuration : cdata)

plugin_sources = [
  'gstyolo26.cpp',
  '../../yolo26_detector.cpp',
  '../../ocsort_tracker.cpp',
]

gst_yolo26 = shared_library('gstyolo26',
  plugin_sources,
  cpp_args : plugin_c_args,
  include_directories : include_directories('../..'),
  dependencies : [gst_dep, gstbase_dep, gstvideo_dep, openvino_dep, opencv_dep, thread_dep],
  install : true,
  install_dir : plugins_install_dir,
)
