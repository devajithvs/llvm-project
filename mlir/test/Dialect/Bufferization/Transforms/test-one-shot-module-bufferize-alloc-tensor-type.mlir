// RUN: mlir-opt %s -test-one-shot-module-bufferize -split-input-file | FileCheck %s

#enc = #test.tensor_encoding<"hello">

// CHECK-LABEL: func.func @alloc_tensor_copy_keeps_encoding(
// CHECK-SAME:    %[[arg:[^:]+]]: memref<4xf32, #test.memref_layout<"hello">>
// CHECK-SAME:  ) -> memref<4xf32, #test.memref_layout<"hello">>
// CHECK:       %[[alloc:.*]] = memref.alloc() {{.*}}: memref<4xf32, #test.memref_layout<"hello">>
// CHECK:       memref.copy %[[arg]], %[[alloc]]
// CHECK:       return %[[alloc]]
func.func @alloc_tensor_copy_keeps_encoding(%arg: tensor<4xf32, #enc>)
    -> tensor<4xf32, #enc> {
  %0 = bufferization.alloc_tensor() copy(%arg)
      <{buffer_type = memref<4xf32, #test.memref_layout<"hello">>}>
      : tensor<4xf32, #enc>
  return %0 : tensor<4xf32, #enc>
}

// -----

#enc = #test.tensor_encoding<"hello">

// CHECK-LABEL: func.func @alloc_tensor_keeps_encoding(
// CHECK-SAME:    %[[size:[^:]+]]: index,
// CHECK:       %[[alloc:.*]] = memref.alloc(%[[size]]) {{.*}}: memref<?xf32, #test.memref_layout<"hello">, 1>
// CHECK:       memref.load %[[alloc]]
func.func @alloc_tensor_keeps_encoding(%size: index, %i: index) -> f32 {
  %0 = bufferization.alloc_tensor(%size)
      <{buffer_type = memref<?xf32, #test.memref_layout<"hello">, 1>}>
      : tensor<?xf32, #enc>
  %1 = tensor.extract %0[%i] : tensor<?xf32, #enc>
  return %1 : f32
}
