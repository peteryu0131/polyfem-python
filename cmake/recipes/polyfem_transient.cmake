# PolyFEM 836c923 constructs InertiaForm before the time integrator has
# any history. Its constructor calls x_tilde() immediately. Build a local
# copy with that one statement moved after init and checkpoint restoration.
# Remove this adapter once the pinned backend has the corrected order.
block()
    set(dir "${POLYFEMPY_POLYFEM_ROOT}/src/polyfem/varforms")
    set(source "${dir}/LinearElasticVarForm.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(READ "${source}" code)

    set(inertia "solve_data_.inertia_form = std::make_shared<solver::InertiaForm>(mass_, *solve_data_.time_integrator);")
    set(weights "solve_data_.elastic_form->set_weight(solve_data_.time_integrator->acceleration_scaling());")
    string(FIND "${code}" "${inertia}" create_at)
    string(FIND "${code}" "restore_checkpoint_integrator(" restore_at)
    string(FIND "${code}" "${weights}" weights_at)
    if(create_at LESS 0 OR restore_at LESS 0 OR weights_at LESS restore_at)
        message(FATAL_ERROR "Review the transient elasticity adapter for this PolyFEM revision")
    endif()

    if(create_at LESS restore_at)
        string(REPLACE "\t\t\t${inertia}\n" "" fixed "${code}")
        if(fixed STREQUAL code)
            message(FATAL_ERROR "Could not move the PolyFEM inertia initialization")
        endif()
        string(REPLACE "${weights}" "${inertia}\n\t\t\t${weights}" fixed "${fixed}")
        set(copy "${CMAKE_CURRENT_BINARY_DIR}/polyfempy_compat/LinearElasticVarForm.cpp")
        file(CONFIGURE OUTPUT "${copy}" CONTENT "${fixed}" @ONLY)
        set_source_files_properties("${copy}" TARGET_DIRECTORY polyfem PROPERTIES INCLUDE_DIRECTORIES "${dir}")

        get_target_property(sources polyfem SOURCES)
        if(NOT source IN_LIST sources)
            message(FATAL_ERROR "LinearElasticVarForm.cpp is missing from the PolyFEM target")
        endif()
        list(REMOVE_ITEM sources "${source}")
        set_property(TARGET polyfem PROPERTY SOURCES "${sources};${copy}")
    endif()
endblock()
