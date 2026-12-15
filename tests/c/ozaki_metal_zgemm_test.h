#ifndef OZAKI_METAL_ZGEMM_TEST_H
#define OZAKI_METAL_ZGEMM_TEST_H


#ifdef OZAKI_ENABLE_TEST_HOOKS
namespace ozaki_zgemm_host {

extern thread_local int z_test_panel_limit;
extern thread_local bool z_test_skip_preencode;

__attribute__((visibility("hidden"))) bool z_test_should_fail_blocked_cb(void);

__attribute__((visibility("hidden"))) bool z_test_should_fail_nocopy_wrap(void);

} // namespace ozaki_zgemm_host
#endif

#endif /* OZAKI_METAL_ZGEMM_TEST_H */
