#pragma once
#include "core/abi/device_spec.hpp"
#include "core/host/status.hpp"
namespace tp::host {
Status probe_device(int device_ordinal, abi::DeviceSpec& out);
std::string format_device_spec(const abi::DeviceSpec& spec);
}
