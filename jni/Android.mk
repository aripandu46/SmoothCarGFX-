LOCAL_PATH := $(call my-dir)

include $(CLEAR_VARS)
LOCAL_MODULE := SmoothCarGFX64
LOCAL_SRC_FILES := main.cpp include/mod/logger.cpp include/mod/config.cpp
LOCAL_C_INCLUDES := $(LOCAL_PATH)/include
LOCAL_LDLIBS := -llog -lEGL -lGLESv3
LOCAL_CPPFLAGS += -O2 -DNDEBUG
include $(BUILD_SHARED_LIBRARY)
