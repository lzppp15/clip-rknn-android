# 保留 JNI 注册入口
-keepclasseswithmembers class com.example.cliprknn.ClipEncoder {
    native <methods>;
}
-keep class com.example.cliprknn.ClipEncoder { *; }
