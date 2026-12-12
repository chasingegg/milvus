#include "segcore/default_fs.h"

#include <stdexcept>

#include "common/EasyAssert.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/filesystem/fs.h"
#include "storage/loon_ffi/property_singleton.h"

namespace milvus::segcore {

namespace {

milvus_storage::ArrowFileSystemPtr
ResolvePrimaryFileSystem(
    const std::shared_ptr<const milvus_storage::api::Properties>& props) {
    if (!props) {
        ThrowInfo(
            ErrorCode::UnexpectedError,
            "{}",
            std::string(
                "GetDefaultArrowFileSystem: LoonFFIPropertiesSingleton not "
                "initialized"));
    }
    auto result = milvus_storage::FilesystemCache::getInstance().get(props, "");
    if (!result.ok()) {
        auto error = milvus_storage::ToSegcoreError(result.status());
        ThrowInfo(error.get_error_code(),
                  "GetDefaultArrowFileSystem: FilesystemCache lookup failed: "
                  "{}",
                  error.what());
    }
    return result.ValueOrDie();
}

}  // namespace

milvus_storage::ArrowFileSystemPtr
GetDefaultArrowFileSystem() {
    return ResolvePrimaryFileSystem(
        storage::LoonFFIPropertiesSingleton::GetInstance().GetProperties());
}

milvus_storage::ArrowFileSystemPtr
GetIndexArrowFileSystem(bool is_external_collection) {
    return ResolvePrimaryFileSystem(
        storage::LoonFFIPropertiesSingleton::GetInstance().GetIndexProperties(
            is_external_collection));
}

}  // namespace milvus::segcore
