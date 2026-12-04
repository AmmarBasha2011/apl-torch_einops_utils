"""مولّد تلقائياً — مكتبة torch_einops_utils لـ APL.

مكتبة torch_einops_utils للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية torch_einops_utils، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TORCH_EINOPS_UTILS_FUNCS = {
    "تورتش_ينوبس_وتيلس_إحصاءات_Z_سكور_إحصاءات": "torch_einops_utils.statistics.ZScoreStats",
    "تورتش_ينوبس_وتيلس_إحصاءات_ز_سكور": "torch_einops_utils.statistics.z_score",
    "تورتش_ينوبس_وتيلس_إحصاءات_ينتروبي": "torch_einops_utils.statistics.entropy",
    "تورتش_ينوبس_وتيلس_بيثون_وتيلس_ميب_ريتورن": "torch_einops_utils.python_utils.maybe_return",
    "تورتش_ينوبس_وتيلس_تابل_إلى_سكالار": "torch_einops_utils.table.to_scalar",
    "تورتش_ينوبس_وتيلس_تابل_سجل_تابل": "torch_einops_utils.table.log_table",
    "تورتش_ينوبس_وتيلس_تابل_فورمات_تابل": "torch_einops_utils.table.format_table",
    "تورتش_ينوبس_وتيلس_تابل_فورمات_قيمة": "torch_einops_utils.table.format_value",
    "تورتش_ينوبس_وتيلس_تابل_هل_نوميريك": "torch_einops_utils.table.is_numeric",
    "تورتش_ينوبس_وتيلس_تابل_يكسيستس": "torch_einops_utils.table.exists",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_أول": "torch_einops_utils.torch_einops_utils.first",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_اعكس_كومسوم": "torch_einops_utils.torch_einops_utils.reverse_cumsum",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_افتراضي": "torch_einops_utils.torch_einops_utils.default",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_اليجن_ديمس_يسار": "torch_einops_utils.torch_einops_utils.align_dims_left",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_اند_ماسكس": "torch_einops_utils.torch_einops_utils.and_masks",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_باتشيد_فهرس_سيليكت": "torch_einops_utils.torch_einops_utils.batched_index_select",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_باك_ويث_ينفيرس": "torch_einops_utils.torch_einops_utils.pack_with_inverse",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_تري_سطّح_ويث_ينفيرس": "torch_einops_utils.torch_einops_utils.tree_flatten_with_inverse",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_تري_طبّق_تينسور": "torch_einops_utils.torch_einops_utils.tree_map_tensor",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_تري_طبّق_ديتاتش": "torch_einops_utils.torch_einops_utils.tree_map_detach",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_تسلسل": "torch_einops_utils.torch_einops_utils.pad_sequence",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_تسلسل_اند_كات": "torch_einops_utils.torch_einops_utils.pad_sequence_and_cat",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_عند_ديم": "torch_einops_utils.torch_einops_utils.pad_at_dim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_عند_ديم_إلى_مولتيبل": "torch_einops_utils.torch_einops_utils.pad_at_dim_to_multiple",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_نديم": "torch_einops_utils.torch_einops_utils.pad_ndim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_ور_ترونكات_عند_ديم": "torch_einops_utils.torch_einops_utils.pad_or_truncate_at_dim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يسار_عند_ديم": "torch_einops_utils.torch_einops_utils.pad_left_at_dim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يسار_عند_ديم_إلى": "torch_einops_utils.torch_einops_utils.pad_left_at_dim_to",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يسار_نديم": "torch_einops_utils.torch_einops_utils.pad_left_ndim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يسار_نديم_إلى": "torch_einops_utils.torch_einops_utils.pad_left_ndim_to",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يمين_عند_ديم": "torch_einops_utils.torch_einops_utils.pad_right_at_dim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يمين_عند_ديم_إلى": "torch_einops_utils.torch_einops_utils.pad_right_at_dim_to",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يمين_نديم": "torch_einops_utils.torch_einops_utils.pad_right_ndim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يمين_نديم_إلى": "torch_einops_utils.torch_einops_utils.pad_right_ndim_to",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_حشو_يمين_نديم_إلى_اند_يكسباند_اس": "torch_einops_utils.torch_einops_utils.pad_right_ndim_to_and_expand_as",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ديتاتش_تينسور": "torch_einops_utils.torch_einops_utils.detach_tensor",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ديفيسيبل_حسب": "torch_einops_utils.torch_einops_utils.divisible_by",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ريدوك_ماسكس": "torch_einops_utils.torch_einops_utils.reduce_masks",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ساف": "torch_einops_utils.torch_einops_utils.safe",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ساف_ستاك": "torch_einops_utils.torch_einops_utils.safe_stack",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ساف_كات": "torch_einops_utils.torch_einops_utils.safe_cat",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_شاب_ويث_ريبلاك": "torch_einops_utils.torch_einops_utils.shape_with_replace",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_شريحة_عند_ديم": "torch_einops_utils.torch_einops_utils.slice_at_dim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_شريحة_يسار_عند_ديم": "torch_einops_utils.torch_einops_utils.slice_left_at_dim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_شريحة_يمين_عند_ديم": "torch_einops_utils.torch_einops_utils.slice_right_at_dim",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_شيفت": "torch_einops_utils.torch_einops_utils.shift",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_شيفت_يسار": "torch_einops_utils.torch_einops_utils.shift_left",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_شيفت_يمين": "torch_einops_utils.torch_einops_utils.shift_right",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_قاموس_أضف": "torch_einops_utils.torch_einops_utils.dict_add",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_قاموس_كومبين": "torch_einops_utils.torch_einops_utils.dict_combine",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_قاموس_مول": "torch_einops_utils.torch_einops_utils.dict_mul",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_قيّد": "torch_einops_utils.torch_einops_utils.clamp",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_كاست_تينسور": "torch_einops_utils.torch_einops_utils.cast_tensor",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_كاست_عنصر": "torch_einops_utils.torch_einops_utils.cast_item",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_كرر_تشابك_إلى_طابق": "torch_einops_utils.torch_einops_utils.repeat_interleave_to_match",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_كومباكت": "torch_einops_utils.torch_einops_utils.compact",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_لينس_إلى_ماسك": "torch_einops_utils.torch_einops_utils.lens_to_mask",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ماسك_بعد": "torch_einops_utils.torch_einops_utils.mask_after",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ماسك_قبل": "torch_einops_utils.torch_einops_utils.mask_before",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ماسكيد_ريدوك": "torch_einops_utils.torch_einops_utils.masked_reduce",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ماسكيد_متوسط": "torch_einops_utils.torch_einops_utils.masked_mean",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ماسكيد_مجموع": "torch_einops_utils.torch_einops_utils.masked_sum",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ميب": "torch_einops_utils.torch_einops_utils.maybe",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ور_ماسكس": "torch_einops_utils.torch_einops_utils.or_masks",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_ونك": "torch_einops_utils.torch_einops_utils.once",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_يدينتيتي": "torch_einops_utils.torch_einops_utils.identity",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_يكسكلوسيف_كومبرود": "torch_einops_utils.torch_einops_utils.exclusive_cumprod",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_يكسكلوسيف_كومسوم": "torch_einops_utils.torch_einops_utils.exclusive_cumsum",
    "تورتش_ينوبس_وتيلس_تورتش_ينوبس_وتيلس_يكسيستس": "torch_einops_utils.torch_einops_utils.exists",
    "تورتش_ينوبس_وتيلس_جراد_بير_عينة_جراد": "torch_einops_utils.grad.PerSampleGrad",
    "تورتش_ينوبس_وتيلس_جراد_بير_عينة_جراد_2": "torch_einops_utils.grad.per_sample_grad",
    "تورتش_ينوبس_وتيلس_جراد_بير_عينة_جراد_فوروارد": "torch_einops_utils.grad.PerSampleGrad.forward",
    "تورتش_ينوبس_وتيلس_جراد_جراد_سكوب": "torch_einops_utils.grad.grad_scope",
    "تورتش_ينوبس_وتيلس_جراد_جراد_كونتيكست": "torch_einops_utils.grad.GradContext",
    "تورتش_ينوبس_وتيلس_جراد_زيرو_ويث_جراد": "torch_einops_utils.grad.zero_with_grad",
    "تورتش_ينوبس_وتيلس_جراد_ستريغت_ثراوغ": "torch_einops_utils.grad.straight_through",
    "تورتش_ينوبس_وتيلس_جراد_ضبط_ناميد_جرادس": "torch_einops_utils.grad.set_named_grads",
    "تورتش_ينوبس_وتيلس_جراد_فروزين": "torch_einops_utils.grad.Frozen",
    "تورتش_ينوبس_وتيلس_جراد_فروزين_جراد": "torch_einops_utils.grad.frozen_grad",
    "تورتش_ينوبس_وتيلس_جراد_فروزين_فوروارد": "torch_einops_utils.grad.Frozen.forward",
    "تورتش_ينوبس_وتيلس_جراد_ماسك_جراد": "torch_einops_utils.grad.mask_grad",
    "تورتش_ينوبس_وتيلس_جراد_مجموع_بير_عينة_جرادس": "torch_einops_utils.grad.sum_per_sample_grads",
    "تورتش_ينوبس_وتيلس_جراد_ناميد_جرادس": "torch_einops_utils.grad.named_grads",
    "تورتش_ينوبس_وتيلس_جراد_ناميد_جرادس_فروم_لوس": "torch_einops_utils.grad.named_grads_from_loss",
    "تورتش_ينوبس_وتيلس_ديفيك_أول_بارام_ور_بوفير": "torch_einops_utils.device.first_param_or_buffer",
    "تورتش_ينوبس_وتيلس_ديفيك_افتراضي": "torch_einops_utils.device.default",
    "تورتش_ينوبس_وتيلس_ديفيك_تري_طبّق_تينسور_إلى_ديفيك": "torch_einops_utils.device.tree_map_tensor_to_device",
    "تورتش_ينوبس_وتيلس_ديفيك_ديفيك_دتيب": "torch_einops_utils.device.device_dtype",
    "تورتش_ينوبس_وتيلس_ديفيك_فالباك_فروم": "torch_einops_utils.device.fallback_from",
    "تورتش_ينوبس_وتيلس_ديفيك_مودول_ديفيك": "torch_einops_utils.device.module_device",
    "تورتش_ينوبس_وتيلس_ديفيك_موف_ينبوتس_إلى_ديفيك": "torch_einops_utils.device.move_inputs_to_device",
    "تورتش_ينوبس_وتيلس_ديفيك_موف_ينبوتس_إلى_مودول_ديفيك": "torch_einops_utils.device.move_inputs_to_module_device",
    "تورتش_ينوبس_وتيلس_ديفيك_يكسيستس": "torch_einops_utils.device.exists",
    "تورتش_ينوبس_وتيلس_ساف_حمّل_ديهيدرات_إعداد": "torch_einops_utils.save_load.dehydrate_config",
    "تورتش_ينوبس_وتيلس_ساف_حمّل_ريهيدرات_إعداد": "torch_einops_utils.save_load.rehydrate_config",
    "تورتش_ينوبس_وتيلس_ساف_حمّل_ساف_حمّل": "torch_einops_utils.save_load.save_load",
    "تورتش_ينوبس_وتيلس_ساف_حمّل_طبّق_قيم": "torch_einops_utils.save_load.map_values",
    "تورتش_ينوبس_وتيلس_ساف_حمّل_يكسيستس": "torch_einops_utils.save_load.exists",
    "تورتش_ينوبس_وتيلس_سامبلينج_ونيفورم": "torch_einops_utils.sampling.uniform",
    "تورتش_ينوبس_وتيلس_سامبلينج_ونيفورم_ليك": "torch_einops_utils.sampling.uniform_like",
    "تورتش_ينوبس_وتيلس_ستابل_كل_بيرناولي_كل": "torch_einops_utils.stable.kl.bernoulli_kl",
    "تورتش_ينوبس_وتيلس_ستابل_كل_كاتيجوريكال_كل": "torch_einops_utils.stable.kl.categorical_kl",
    "تورتش_ينوبس_وتيلس_ستابل_كل_كل_ديفيرجينك": "torch_einops_utils.stable.kl.kl_divergence",
    "تورتش_ينوبس_وتيلس_سيليكتورس_ريسولف_باراميتيرس": "torch_einops_utils.selectors.resolve_parameters",
    "تورتش_ينوبس_وتيلس_سيليكتورس_ريسولف_مودوليس": "torch_einops_utils.selectors.resolve_modules",
    "تورتش_ينوبس_وتيلس_شاب_اسيرت_شاب": "torch_einops_utils.shape.assert_shape",
    "تورتش_ينوبس_وتيلس_شاب_افتراضي": "torch_einops_utils.shape.default",
    "تورتش_ينوبس_وتيلس_شاب_بارس_باتيرن": "torch_einops_utils.shape.parse_pattern",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب": "torch_einops_utils.shape.ParsedShape",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_اكسيس": "torch_einops_utils.shape.ParsedShape.axis",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_جلب": "torch_einops_utils.shape.ParsedShape.get",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_ريبلاك": "torch_einops_utils.shape.ParsedShape.replace",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_عناصر": "torch_einops_utils.shape.ParsedShape.items",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_قيم": "torch_einops_utils.shape.ParsedShape.values",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_مطابقات": "torch_einops_utils.shape.ParsedShape.matches",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_مفاتيح": "torch_einops_utils.shape.ParsedShape.keys",
    "تورتش_ينوبس_وتيلس_شاب_بارسيد_شاب_ونباك": "torch_einops_utils.shape.ParsedShape.unpack",
    "تورتش_ينوبس_وتيلس_شاب_توكين": "torch_einops_utils.shape.Token",
    "تورتش_ينوبس_وتيلس_شاب_حجم": "torch_einops_utils.shape.size",
    "تورتش_ينوبس_وتيلس_شاب_ديفيسيبل_حسب": "torch_einops_utils.shape.divisible_by",
    "تورتش_ينوبس_وتيلس_شاب_شاب": "torch_einops_utils.shape.shape",
    "تورتش_ينوبس_وتيلس_شاب_شاب_خطأ": "torch_einops_utils.shape.ShapeError",
    "تورتش_ينوبس_وتيلس_شاب_طابق": "torch_einops_utils.shape.match",
    "تورتش_ينوبس_وتيلس_شاب_فاليدات_اسم": "torch_einops_utils.shape.validate_name",
    "تورتش_ينوبس_وتيلس_شاب_هل_انونيماوس_ور_نوم": "torch_einops_utils.shape.is_anonymous_or_num",
    "تورتش_ينوبس_وتيلس_شاب_هل_شاب": "torch_einops_utils.shape.is_shape",
    "تورتش_ينوبس_وتيلس_شاب_يكسيستس": "torch_einops_utils.shape.exists",
    "تورتش_ينوبس_وتيلس_ماث_باراليل_كومبونينت": "torch_einops_utils.math.parallel_component",
    "تورتش_ينوبس_وتيلس_ماث_سليرب": "torch_einops_utils.math.slerp",
    "تورتش_ينوبس_وتيلس_ماث_كومبونينتس": "torch_einops_utils.math.components",
    "تورتش_ينوبس_وتيلس_ماث_ل_2_نورم": "torch_einops_utils.math.l2norm",
    "تورتش_ينوبس_وتيلس_ماث_ورثوجونال_كومبونينت": "torch_einops_utils.math.orthogonal_component",
    "تورتش_ينوبس_وتيلس_ن_تيمب_يفال": "torch_einops_utils.nn.temp_eval",
    "تورتش_ينوبس_وتيلس_ن_ريسيدوال": "torch_einops_utils.nn.Residual",
    "تورتش_ينوبس_وتيلس_ن_ريسيدوال_فوروارد": "torch_einops_utils.nn.Residual.forward",
    "تورتش_ينوبس_وتيلس_ن_سيكوينتيال": "torch_einops_utils.nn.Sequential",
    "تورتش_ينوبس_وتيلس_ن_عدد_باراميتيرس": "torch_einops_utils.nn.count_parameters",
    "تورتش_ينوبس_وتيلس_ن_لامبدا": "torch_einops_utils.nn.Lambda",
    "تورتش_ينوبس_وتيلس_ن_لامبدا_فوروارد": "torch_einops_utils.nn.Lambda.forward",
    "تورتش_ينوبس_وتيلس_ن_يدينتيتي": "torch_einops_utils.nn.Identity",
    "تورتش_ينوبس_وتيلس_ن_يدينتيتي_فوروارد": "torch_einops_utils.nn.Identity.forward",
}

TORCH_EINOPS_UTILS_CONSTS = {
    "تورتش_ينوبس_وتيلس_شاب_ديليميتيرس": "torch_einops_utils.shape.DELIMITERS",
}

IMPORT_MODULES = ['torch_einops_utils', 'torch_einops_utils.device', 'torch_einops_utils.freeze', 'torch_einops_utils.grad', 'torch_einops_utils.math', 'torch_einops_utils.nn', 'torch_einops_utils.python_utils', 'torch_einops_utils.sampling', 'torch_einops_utils.save_load', 'torch_einops_utils.selectors', 'torch_einops_utils.shape', 'torch_einops_utils.stable.kl', 'torch_einops_utils.stable.softmax', 'torch_einops_utils.statistics', 'torch_einops_utils.table', 'torch_einops_utils.torch_einops_utils']
IMPORT_CHECK = r"(?<![\w.])(?:torch_einops_utils)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TORCH_EINOPS_UTILS_HELP = [
    "# torch_einops_utils - مكتبة torch_einops_utils للغة APL",
]

_TORCH_EINOPS_UTILS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _torch_einops_utils_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TORCH_EINOPS_UTILS_CONSTS:
        return TORCH_EINOPS_UTILS_CONSTS[word]
    if word in TORCH_EINOPS_UTILS_FUNCS:
        return TORCH_EINOPS_UTILS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TORCH_EINOPS_UTILS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TORCH_EINOPS_UTILS_TOKEN.sub(_torch_einops_utils_replace, text)
