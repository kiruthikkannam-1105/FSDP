// // cachingAllocator.cpp
// #include "cachingAllocator.hpp"

// #include <algorithm>
// #include <cassert>
// #include <cstring>
// #include <iostream>
// #include <stdexcept>
// #include <sstream>

// // -----------------------------
// // Helpers & comparators
// // -----------------------------


// //splitting not happening properly
// //Binning is still not yet implemented




// CachingAllocator::CachingAllocator()
//         : total_allocated_(0), total_free_(0) {
//     }

// CachingAllocator::~CachingAllocator() {
//     try {
//         emptyCache(Device::CUDA);
//     } catch (...) {
//         // Don't throw from destructor
//     }
// }


// size_t CachingAllocator::roundMemorySize(size_t size) const {
//     if (size == 0) return 0;
//     if (size < ONE_MB) {
//         // round up to ALIGNMENT (512) for small sizes
//         size_t rem = size % ALIGNMENT;
//         if (rem == 0) return size;
//         return size + (ALIGNMENT - rem);
//     } else {
//         // round up to 1MB for large sizes (coarser granularity)
//         size_t rem = size % ONE_MB;
//         if (rem == 0) return size;
//         return size + (ONE_MB - rem);
//     }
// }

// PoolType CachingAllocator::selectPoolType(size_t size) const {
//     return (size < ONE_MB) ? PoolType::SMALL : PoolType::LARGE;
// }

// /*
//  * Find the best-fit block in the pool (smallest block >= requested size).
//  * Using multiset ordered by size — we lower_bound on a fake Block with requested size.
//  */

// bool isround(size_t size){
//     return size>=ONE_MB?size%ONE_MB==0:size%ALIGNMENT==0;
// }


// Block* CachingAllocator::findBestFit(std::multiset<Block*, CompareBySize>& pool, size_t size) {
//     if (pool.empty()) return nullptr;
//     Block fake(nullptr, size, PoolType::SMALL, 0);
//     auto it = pool.lower_bound(&fake);
//     if (it == pool.end()) return nullptr;
//     return *it;
// }

// Block* CachingAllocator::maybeSplitBlock(Block* block, size_t requested_size) {
//     assert(block);
//     if (block->size < requested_size) return nullptr;

//     size_t rsize = roundMemorySize(requested_size);
//     size_t remaining = block->size - rsize;

//     if (remaining < MIN_SPLIT || !isround(remaining)) {
//         block->active = true;
//         return nullptr;
//     }

//     // Create remainder block
//     void* remainder_addr = reinterpret_cast<void*>(reinterpret_cast<char*>(block->addr) + rsize);
//     Block* rem = new Block(remainder_addr, remaining, block->pool_type, false, block->stream);

//     // Link
//     rem->prev = block;
//     rem->next = block->next;
//     if (block->next) block->next->prev = rem;
//     block->next = rem;

//     block->size = rsize;
//     block->active = true;

//     // Insert remainder into ptr_to_block_ and total_free_ counter
//     ptr_to_block_[rem->addr] = rem;
//     total_free_.fetch_add(rem->size, std::memory_order_relaxed);

//     return rem;
// }



// /*
//  * Allocate a new block from GPU using cudaMalloc. On success, store Block in the stream's all_blocks.
//  */
// Block* CachingAllocator::allocNewBlock(size_t size, cudaStream_t stream, PoolType pool_type) {
//     void* dev_ptr = nullptr;
//     size_t sizeRounded=roundMemorySize(size);
//     cudaError_t err = cudaMalloc(&dev_ptr, sizeRounded);
//     if (err != cudaSuccess) {
//         std::ostringstream os;
//         os << "cudaMalloc failed (" << cudaGetErrorString(err) << ") for size " << sizeRounded;
//         throw std::runtime_error(os.str());
//     }

//     Block* b = new Block(dev_ptr, sizeRounded, pool_type, true, stream);

//     // record ownership in stream_to_cache_
//     {
//         // lock briefly to push into all_blocks
//         // std::lock_guard<std::mutex> lk(mutex_);
//         // find or create internal stream entry
//         auto it = stream_to_cache_.find(stream);
//         if (it == stream_to_cache_.end()) {
//             StreamInternal si;
//             si.all_blocks.push_back(b);
//             stream_to_cache_.emplace(stream, std::move(si));
//         } else {
//             it->second.all_blocks.push_back(b);
//         }
//     }

//     ptr_to_block_[dev_ptr]=b;


//     total_allocated_.fetch_add(sizeRounded, std::memory_order_relaxed);
//     return b;
// }

// Block* CachingAllocator::findBlock(void* ptr) {
//     auto it = ptr_to_block_.find(ptr);
//     if (it != ptr_to_block_.end()) return it->second;
//     return nullptr;
// }

// Block* CachingAllocator::requestMemory(size_t size, PoolType pool_type, cudaStream_t stream) {
//     size_t rsize = roundMemorySize(size);
//     // std::lock_guard<std::mutex> lk(mutex_);
//     return allocNewBlock(rsize, stream, pool_type);
// }
// size_t CachingAllocator::memoryAllocated() const {
//     return total_allocated_.load(std::memory_order_relaxed);
// }
// size_t CachingAllocator::memoryFree() const {
//     return total_free_.load(std::memory_order_relaxed);
// }


// void* CachingAllocator::allocateMemory(size_t size, cudaStream_t stream) {
//     if (size == 0) return nullptr;

//     size_t rsize = roundMemorySize(size);
//     PoolType pool_type = selectPoolType(rsize);

//     // Ensure stream entry exists
//     auto sit = stream_to_cache_.find(stream);
//     if (sit == stream_to_cache_.end()) {
//         stream_to_cache_.emplace(stream, StreamInternal{});
//         sit = stream_to_cache_.find(stream);
//     }
//     StreamInternal &internal = sit->second;

//     std::multiset<Block*, CompareBySize> &pool =
//         (pool_type == PoolType::SMALL) ? internal.small_pool : internal.large_pool;

//     // Look for best-fit block in pool
//     Block* candidate = findBestFit(pool, rsize);
//     if (candidate) {
//         pool.erase(pool.find(candidate));

//         // Maybe split if large enough
//         Block* rem = maybeSplitBlock(candidate, rsize);
//         if (rem != nullptr) {
//             pool.insert(rem); // Insert remainder into pool, not all_blocks!
//         }

//         total_free_.fetch_sub(candidate->size, std::memory_order_relaxed);
//         return candidate->addr;
//     }

//     // Cache miss -> allocate new block
//     Block* nb = allocNewBlock(rsize, stream, pool_type);
//     nb->active = true;
//     return nb->addr;
// }


// // /*
// //  * freeMemory:
// //  * - marks block free
// //  * - attempts to merge with adjacent free blocks (if they exist and are from same stream)
// //  * - inserts into appropriate pool
// //  */
// void CachingAllocator::freeMemory(void* ptr) {
//     if (!ptr) return;

//     auto it = ptr_to_block_.find(ptr);
//     if (it == ptr_to_block_.end()) {
//         std::cerr << "[CachingAllocator] warning: free unknown pointer " << ptr << std::endl;
//         return;
//     }

//     Block* block = it->second;

//     if (!block->active) {
//         std::cerr << "[CachingAllocator] warning: double free at " << block->addr << std::endl;
//         return;
//     }

//     block->active = false;
//     total_free_.fetch_add(block->size, std::memory_order_relaxed);

//     // Get stream internal
//     auto sit = stream_to_cache_.find(block->stream);
//     if (sit == stream_to_cache_.end()) {
//         stream_to_cache_.emplace(block->stream, StreamInternal{});
//         sit = stream_to_cache_.find(block->stream);
//     }
//     StreamInternal &internal = sit->second;

//     // Pool reference
//     auto &pool = (block->pool_type == PoolType::SMALL) ? internal.small_pool : internal.large_pool;

//     // Merge adjacent free blocks
//     Block* merged = nullptr;
//     while ((merged = mergeBlockPrev(block, block->pool_type, internal)) != nullptr) {
//         // already removed from pool & ptr_to_block_ inside merge
//     }
//     while ((merged = mergeBlockNext(block, block->pool_type, internal)) != nullptr) {
//         // already removed from pool & ptr_to_block_ inside merge
//     }

//     // Insert the (possibly merged) block into pool
//     pool.insert(block);
// }


// Block* CachingAllocator::mergeBlockPrev(Block*& block, PoolType pool_type, StreamInternal &internal) {
//     if (!block || !block->prev) return nullptr;

//     Block* prevBlock = block->prev;
//     if (!prevBlock->active && prevBlock->stream == block->stream) {
//         // Mergeable
//         prevBlock->size += block->size;

//         // Update linked list
//         prevBlock->next = block->next;
//         if (block->next) block->next->prev = prevBlock;

//         block->prev = nullptr;
//         block->next = nullptr;

//         // Remove block from pool (if it’s there)
//         auto &pool = (pool_type == PoolType::SMALL) ? internal.small_pool : internal.large_pool;
//         auto it = pool.find(block);
//         if (it != pool.end()) pool.erase(it);

//         // Remove from ptr_to_block_ map
//         ptr_to_block_.erase(block->addr);

//         // Do NOT delete! Ownership remains in all_blocks for emptyCache
//         Block* mergedBlock = block;
//         block = prevBlock;  // return merged block
//         return mergedBlock;
//     }
//     return nullptr;
// }

// Block* CachingAllocator::mergeBlockNext(Block* block, PoolType pool_type, StreamInternal &internal) {
//     if (!block || !block->next) return nullptr;

//     Block* nextBlock = block->next;
//     if (!nextBlock->active && nextBlock->stream == block->stream) {
//         // Mergeable
//         block->size += nextBlock->size;

//         // Update linked list
//         block->next = nextBlock->next;
//         if (nextBlock->next) nextBlock->next->prev = block;

//         nextBlock->prev = nullptr;
//         nextBlock->next = nullptr;

//         // Remove nextBlock from pool (if it’s there)
//         auto &pool = (block->pool_type == PoolType::SMALL) ? internal.small_pool : internal.large_pool;
//         auto it = pool.find(nextBlock);
//         if (it != pool.end()) pool.erase(it);

//         // Remove from ptr_to_block_ map
//         ptr_to_block_.erase(nextBlock->addr);

//         // Do NOT delete! Ownership remains in all_blocks
//         return nextBlock;
//     }
//     return nullptr;
// }

// /*
//  * Force an allocation from GPU (explicit API)
//  */


// /*
//  * emptyCache:
//  * Frees all GPU memory we own (for the given device). If device==CPU, does nothing for GPU memory.
//  * NOTE: This is destructive: all Block* pointers returned earlier become invalid.
//  */
// void CachingAllocator::emptyCache(Device device) {
//     if (device == Device::CPU) {
//         // nothing to free on CPU from this allocator
//         return;
//     }

//     // std::lock_guard<std::mutex> lk(mutex_);

//     std::unordered_set<Block*> deleted_blocks_;

//     // For each stream, free all blocks' device memory
//     for (auto &entry : stream_to_cache_) {
//         StreamInternal &internal = entry.second;
//         for (Block* b : internal.all_blocks) {
//             if(b==nullptr) continue;  //to check if we are trying to delete a nullptr block
//             else if(deleted_blocks_.find(b)!=deleted_blocks_.end()){ //this block will help us to check if the block is already deleted and we are trying to delete again
//                 std::cerr << "Trying to delete the same block again"<<std::endl;
//                 continue;
//             }
//             else if (b->addr && b->owns_memory) {  
//                 cudaError_t err = cudaFree(b->addr);
//                 if (err != cudaSuccess) {
//                     std::cerr << "[CachingAllocator] cudaFree failed for " << b->addr
//                               << " : " << cudaGetErrorString(err) << '\n';
//                     // continue trying to free others
//                 } else {
//                     total_allocated_.fetch_sub(b->size, std::memory_order_relaxed);
//                 }
//                 deleted_blocks_.insert(b);
//                 ptr_to_block_.erase(b->addr);
//                 delete b;  
//             }
            

            
//         }
//         internal.all_blocks.clear();
//         internal.small_pool.clear();
//         internal.large_pool.clear();
//     }
//     stream_to_cache_.clear();

//     total_free_.store(0, std::memory_order_relaxed);
// }

// /*
//  * memoryAllocated & memoryFree
//  */


// void CachingAllocator::printStats() const {
//     // std::lock_guard<std::mutex> lk(mutex_);
//     std::cout << "CachingAllocator stats:\n";
//     std::cout << "  Total allocated (bytes): " << memoryAllocated() << '\n';
//     std::cout << "  Total free in caches (bytes): " << memoryFree() << '\n';
//     std::cout << "  Streams cached: " << stream_to_cache_.size() << '\n';
//     for (auto &entry : stream_to_cache_) {
//         const StreamInternal &internal = entry.second; // const because this function is const
//         size_t small_count = internal.small_pool.size();
//         size_t large_count = internal.large_pool.size();

//         std::cout << "    Stream [" << reinterpret_cast<std::uintptr_t>(entry.first) << "]: small_blocks=" 
//                 << small_count
//                 << ", large_blocks=" << large_count 
//                 << ", total_blocks_owned=" << internal.all_blocks.size() << '\n';
//     }
// }

// /*
//  * Check if block currently allocated
//  */
// bool CachingAllocator::isAllocated(Block* block) {
//     if (!block) return false;
//     return block->active;
// }


#include "cachingAllocator.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <unordered_set>

CachingAllocator::CachingAllocator() 
    : total_allocated_(0), total_free_(0) {}

CachingAllocator::~CachingAllocator() {
    try {
        emptyCache(Device::CUDA);
    } catch (...) {}
}

// Round memory to alignment or 1MB
size_t CachingAllocator::roundMemorySize(size_t size) const {
    if(size == 0) return 0;
    if(size < ONE_MB) return ((size + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT;
    return ((size + ONE_MB - 1) / ONE_MB) * ONE_MB;
}

PoolType CachingAllocator::selectPoolType(size_t size) const {
    return (size < ONE_MB) ? PoolType::SMALL : PoolType::LARGE;
}

bool isround(size_t size) {
    return size >= ONE_MB ? size % ONE_MB == 0 : size % ALIGNMENT == 0;
}

// ---------------- Find & split ----------------
Block* CachingAllocator::findBestFit(std::multiset<Block*, CompareBySize>& pool, size_t size) {
    if(pool.empty()) return nullptr;
    Block fake(nullptr, size, PoolType::SMALL, false);
    auto it = pool.lower_bound(&fake);
    return it == pool.end() ? nullptr : *it;
}

Block* CachingAllocator::maybeSplitBlock(Block* block, size_t requested_size) {
    assert(block);
    if(block->size < requested_size) return nullptr;

    size_t rsize = roundMemorySize(requested_size);
    size_t remaining = block->size - rsize;
    if(remaining < MIN_SPLIT || !isround(remaining)) {
        block->active = true;
        return nullptr;
    }

    // Create remainder
    void* rem_addr = reinterpret_cast<char*>(block->addr) + rsize;
    Block* rem = new Block(rem_addr, remaining, block->pool_type, false, block->stream);

    // Link
    rem->prev = block;
    rem->next = block->next;
    if(block->next) block->next->prev = rem;
    block->next = rem;

    block->size = rsize;
    block->active = true;

    // Track remainder
    ptr_to_block_[rem->addr] = rem;
    total_free_.fetch_add(rem->size, std::memory_order_relaxed);

    return rem;
}

// ---------------- GPU allocation ----------------
Block* CachingAllocator::allocNewBlock(size_t size, cudaStream_t stream, PoolType pool_type) {
    void* dev_ptr = nullptr;
    size_t rsize = roundMemorySize(size);
    cudaError_t err = cudaMalloc(&dev_ptr, rsize);
    if(err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
    }

    Block* b = new Block(dev_ptr, rsize, pool_type, true, stream);

    auto it = stream_to_cache_.find(stream);
    if(it == stream_to_cache_.end()) {
        StreamInternal si;
        si.all_blocks.push_back(b);
        stream_to_cache_.emplace(stream, std::move(si));
    } else {
        it->second.all_blocks.push_back(b);
    }

    ptr_to_block_[dev_ptr] = b;
    total_allocated_.fetch_add(rsize, std::memory_order_relaxed);
    return b;
}

Block* CachingAllocator::requestMemory(size_t size, PoolType pool_type, cudaStream_t stream) {
    return allocNewBlock(size, stream, pool_type);
}

// ---------------- Memory allocation ----------------
void* CachingAllocator::allocateMemory(size_t size, cudaStream_t stream) {
    if(size == 0) return nullptr;
    size_t rsize = roundMemorySize(size);
    PoolType pool_type = selectPoolType(rsize);

    auto sit = stream_to_cache_.find(stream);
    if(sit == stream_to_cache_.end()) {
        stream_to_cache_.emplace(stream, StreamInternal{});
        sit = stream_to_cache_.find(stream);
    }
    StreamInternal &internal = sit->second;
    auto &pool = (pool_type == PoolType::SMALL ? internal.small_pool : internal.large_pool);

    Block* candidate = findBestFit(pool, rsize);
    if(candidate) {
        pool.erase(pool.find(candidate));
        Block* rem = maybeSplitBlock(candidate, rsize);
        if(rem) pool.insert(rem);
        total_free_.fetch_sub(candidate->size, std::memory_order_relaxed);
        return candidate->addr;
    }

    Block* nb = allocNewBlock(rsize, stream, pool_type);
    nb->active = true;
    return nb->addr;
}

// ---------------- Memory free ----------------
void CachingAllocator::freeMemory(void* ptr) {
    if(!ptr) return;
    auto it = ptr_to_block_.find(ptr);
    if(it == ptr_to_block_.end()) {
        std::cerr << "[CachingAllocator] warning: free unknown pointer " << ptr << "\n";
        return;
    }

    Block* block = it->second;
    if(!block->active) {
        std::cerr << "[CachingAllocator] warning: double free at " << block->addr << "\n";
        return;
    }

    block->active = false;
    total_free_.fetch_add(block->size, std::memory_order_relaxed);

    auto sit = stream_to_cache_.find(block->stream);
    if(sit == stream_to_cache_.end()) {
        stream_to_cache_.emplace(block->stream, StreamInternal{});
        sit = stream_to_cache_.find(block->stream);
    }
    StreamInternal &internal = sit->second;
    auto &pool = (block->pool_type == PoolType::SMALL ? internal.small_pool : internal.large_pool);

    // Merge
    while(mergeBlockPrev(block, block->pool_type, internal));
    while(mergeBlockNext(block, block->pool_type, internal));

    pool.insert(block);
}

// ---------------- Merge helpers ----------------
Block* CachingAllocator::mergeBlockPrev(Block*& block, PoolType pool_type, StreamInternal &internal) {
    if(!block || !block->prev) return nullptr;
    Block* prev = block->prev;
    if(!prev->active && prev->stream == block->stream) {
        prev->size += block->size;
        prev->next = block->next;
        if(block->next) block->next->prev = prev;

        ptr_to_block_.erase(block->addr);
        auto &pool = (pool_type == PoolType::SMALL ? internal.small_pool : internal.large_pool);
        pool.erase(block);

        delete block;
        block = prev;
        return prev;
    }
    return nullptr;
}

Block* CachingAllocator::mergeBlockNext(Block* block, PoolType pool_type, StreamInternal &internal) {
    if(!block || !block->next) return nullptr;
    Block* next = block->next;
    if(!next->active && next->stream == block->stream) {
        block->size += next->size;
        block->next = next->next;
        if(next->next) next->next->prev = block;

        ptr_to_block_.erase(next->addr);
        auto &pool = (pool_type == PoolType::SMALL ? internal.small_pool : internal.large_pool);
        pool.erase(next);

        delete next;
        return block;
    }
    return nullptr;
}

// ---------------- Empty cache ----------------
void CachingAllocator::emptyCache(Device device) {
    if (device == Device::CPU) return;

    std::unordered_set<Block*> deleted;

    // Delete all blocks in ptr_to_block_
    for (auto &entry : ptr_to_block_) {
        Block* b = entry.second;
        if (b && deleted.count(b) == 0) {
            if (b->addr && b->owns_memory) {
                cudaError_t err = cudaFree(b->addr);
                if (err != cudaSuccess) {
                    std::cerr << "[CachingAllocator] cudaFree failed for " << b->addr
                              << ": " << cudaGetErrorString(err) << "\n";
                } else {
                    total_allocated_.fetch_sub(b->size, std::memory_order_relaxed);
                }
            }
            deleted.insert(b);
            delete b;
        }
    }

    ptr_to_block_.clear();

    // Clear per-stream pools
    for (auto &entry : stream_to_cache_) {
        entry.second.all_blocks.clear();
        entry.second.small_pool.clear();
        entry.second.large_pool.clear();
    }

    stream_to_cache_.clear();
    total_free_.store(0, std::memory_order_relaxed);
}


// ---------------- Stats ----------------
void CachingAllocator::printStats() const {
    std::cout << "CachingAllocator stats:\n";
    std::cout << "  Total allocated: " << memoryAllocated() << "\n";
    std::cout << "  Total free: " << memoryFree() << "\n";
    std::cout << "  Streams cached: " << stream_to_cache_.size() << "\n";
    for(auto &entry : stream_to_cache_) {
        const StreamInternal &internal = entry.second;
        std::cout << "    Stream [" << reinterpret_cast<std::uintptr_t>(entry.first) 
                  << "]: small_blocks=" << internal.small_pool.size()
                  << ", large_blocks=" << internal.large_pool.size()
                  << ", total_blocks_owned=" << internal.all_blocks.size() << "\n";
    }

}
// void CachingAllocator::printStats() const {
//     std::cout << "CachingAllocator stats:\n";
//     std::cout << "  Total allocated: " << memoryAllocated() << " bytes\n";
//     std::cout << "  Total free: " << memoryFree() << " bytes\n";
//     std::cout << "  Streams cached: " << stream_to_cache_.size() << "\n";
//     std::cout << "  ptr_to_block_ size: " << ptr_to_block_.size() << "\n";
//     std::cout << "  freed_addrs size: " << freed_addrs.size() << "\n";

//     for (auto &entry : stream_to_cache_) {
//         const cudaStream_t stream = entry.first;
//         const StreamInternal &internal = entry.second;

//         size_t small_pool_bytes = 0;
//         for (auto blk : internal.small_pool) small_pool_bytes += blk->size;

//         size_t large_pool_bytes = 0;
//         for (auto blk : internal.large_pool) large_pool_bytes += blk->size;

//         size_t all_blocks_bytes = 0;
//         for (auto blk : internal.all_blocks) all_blocks_bytes += blk->size;

//         std::cout << "    Stream [" << reinterpret_cast<std::uintptr_t>(stream) << "]:\n";
//         std::cout << "      small_pool count=" << internal.small_pool.size() 
//                   << ", total bytes=" << small_pool_bytes << "\n";
//         std::cout << "      large_pool count=" << internal.large_pool.size() 
//                   << ", total bytes=" << large_pool_bytes << "\n";
//         std::cout << "      all_blocks count=" << internal.all_blocks.size() 
//                   << ", total bytes=" << all_blocks_bytes << "\n";
//     }

//     std::cout << "  total_allocated_: " << total_allocated_.load() << " bytes\n";
//     std::cout << "  total_free_: " << total_free_.load() << " bytes\n";
// }


bool CachingAllocator::isAllocated(Block* block) {
    return block ? block->active : false;
}

size_t CachingAllocator::memoryAllocated() const {
    return total_allocated_.load(std::memory_order_relaxed);
}
size_t CachingAllocator::memoryFree() const {
    return total_free_.load(std::memory_order_relaxed);
}
